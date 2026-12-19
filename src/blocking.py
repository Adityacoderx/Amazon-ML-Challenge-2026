"""Candidate generation (blocking).

Every Source-2/3 record belongs to at most one Source-1 entity, so retrieval is
done from the record side: each S2/S3 record retrieves its top-k most similar
S1 entities *within the same country* through several independent TF-IDF
channels (name char n-grams, address tokens, name+address combined). The union
of channels is the candidate set. Using several channels keeps recall high when
one field is corrupted (e.g. a trade name with the same address, or an empty
address with the same name).
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn
from keyblock import key_candidates, token_df

CHANNELS = ('name', 'addr', 'combo')


def _fit_vectorizers(s1_core, s1_addr, max_df=None):
    max_df = max_df or {}
    name_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3), min_df=2, max_df=max_df.get('name', 1.0),
                               sublinear_tf=True, dtype=np.float32)
    addr_vec = TfidfVectorizer(analyzer='word', token_pattern=r'[a-z0-9]+', min_df=1, max_df=max_df.get('addr', 1.0),
                               sublinear_tf=True, dtype=np.float32)
    word_vec = TfidfVectorizer(analyzer='word', token_pattern=r'[a-z0-9]+', min_df=1, max_df=max_df.get('combo', 1.0),
                               sublinear_tf=True, dtype=np.float32)
    name_vec.fit(s1_core)
    addr_vec.fit(s1_addr)
    word_vec.fit([a + ' ' + b for a, b in zip(s1_core, s1_addr)])
    return name_vec, addr_vec, word_vec


def _matrices(vecs, core, addr):
    name_vec, addr_vec, word_vec = vecs
    return {
        'name': name_vec.transform(core),
        'addr': addr_vec.transform(addr),
        'combo': word_vec.transform([a + ' ' + b for a, b in zip(core, addr)]),
    }


def generate_candidates(s1, q, k=None, n_threads=4, chunk=200_000, max_df=None, log=None, keep=8, key_per_q=4):
    """s1/q: dict with arrays 'core', 'addr', 'country'. Returns dict of arrays:
    q_idx, s1_idx and one score column per channel (0 when not retrieved there)."""
    k = k or {'name': 6, 'addr': 6, 'combo': 8}
    out_q, out_s, out_ch, out_sc = [], [], [], []
    key_q, key_s, key_h = [], [], []
    countries = np.unique(np.concatenate([s1['country'], q['country']]))
    for c in countries:
        si = np.where(s1['country'] == c)[0]
        qi = np.where(q['country'] == c)[0]
        if len(si) == 0 or len(qi) == 0:
            continue
        if key_per_q:
            dfc = token_df(s1['core'][si]); dfa = token_df(s1['addr'][si])
            kq, ks, kh = key_candidates(s1, q, si, qi, dfc, dfa, per_q=key_per_q)
            key_q.append(kq); key_s.append(ks); key_h.append(kh)
            if log: log(f'  key-blocking {c}: {len(kq)} pairs')
        vecs = _fit_vectorizers(s1['core'][si].tolist(), s1['addr'][si].tolist(), max_df)
        S = _matrices(vecs, s1['core'][si].tolist(), s1['addr'][si].tolist())
        ST = {ch: S[ch].T.tocsr() for ch in CHANNELS}
        for st in range(0, len(qi), chunk):
            sub = qi[st:st + chunk]
            Q = _matrices(vecs, q['core'][sub].tolist(), q['addr'][sub].tolist())
            for ci, ch in enumerate(CHANNELS):
                if not k.get(ch):
                    continue
                M = sp_matmul_topn(Q[ch], ST[ch], top_n=k[ch], threshold=0.05,
                                   n_threads=n_threads).tocoo()
                out_q.append(sub[M.row]); out_s.append(si[M.col])
                out_ch.append(np.full(len(M.row), ci, np.int8)); out_sc.append(M.data.astype(np.float32))
            if log: log(f'  blocking {c}: {min(st + chunk, len(qi))}/{len(qi)} queries')
    qa = np.concatenate(out_q); sa = np.concatenate(out_s)
    cha = np.concatenate(out_ch); sca = np.concatenate(out_sc)
    # pivot to one row per (q, s1) pair with a score per channel
    key = qa.astype(np.int64) * (int(sa.max()) + 1) + sa
    uniq, inv = np.unique(key, return_inverse=True)
    res = {'q_idx': (uniq // (int(sa.max()) + 1)).astype(np.int64),
           's1_idx': (uniq % (int(sa.max()) + 1)).astype(np.int64)}
    for ci, ch in enumerate(CHANNELS):
        col = np.zeros(len(uniq), np.float32)
        m = cha == ci
        np.maximum.at(col, inv[m], sca[m])
        res['sc_' + ch] = col
    # cheap pre-filter: keep the `keep` best candidates per record by retrieval score.
    # This is the stage-1 candidate set scored by LightGBM (stage 2 narrows it to candidate_pairs.tsv).
    if keep:
        pre = res['sc_combo'] + 0.5 * res['sc_name'] + 0.5 * res['sc_addr']
        order = np.lexsort((-pre, res['q_idx']))
        qs = res['q_idx'][order]
        start = np.r_[0, np.flatnonzero(np.diff(qs)) + 1]
        rank = np.arange(len(qs)) - np.repeat(start, np.diff(np.r_[start, len(qs)]))
        sel = np.sort(order[rank < keep])
        res = {kk: v[sel] for kk, v in res.items()}
    if key_q:
        kq = np.concatenate(key_q); ks = np.concatenate(key_s)
        M = int(max(res['s1_idx'].max(), ks.max() if len(ks) else 0)) + 1
        have = set((res['q_idx'] * M + res['s1_idx']).tolist())
        kk = kq * M + ks
        new = np.array([x not in have for x in kk.tolist()], bool)
        for name in ('sc_name', 'sc_addr', 'sc_combo'):
            res[name] = np.concatenate([res[name], np.zeros(new.sum(), np.float32)])
        res['q_idx'] = np.concatenate([res['q_idx'], kq[new]])
        res['s1_idx'] = np.concatenate([res['s1_idx'], ks[new]])
        o = np.lexsort((res['s1_idx'], res['q_idx']))
        res = {k2: v[o] for k2, v in res.items()}
    return res
