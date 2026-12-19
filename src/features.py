"""Pairwise features for (Source-1 entity, Source-2/3 record) candidate pairs.

Feature groups
  * TF-IDF cosines per channel (name char-3grams, address words, name+address words)
  * rapidfuzz string similarities on full name, core name and address
  * house/street number agreement (the strongest single identity signal)
  * IDF-weighted token overlap on core name and address (directional)
  * record-level flags (empty address, native-script name, source)
  * competition features: how this S1 ranks among all candidates of the record
    and vice versa, and the margin to the best alternative. These let the model
    reason "this record fits S1-A, but fits S1-B even better".
No feature uses the country label directly, so unseen countries (France) are
handled by the same function.
"""
import math
from multiprocessing import Pool
from collections import Counter

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein
from rapidfuzz.process import cpdist
from sklearn.feature_extraction.text import TfidfVectorizer


def _rowdot(A, B):
    return np.asarray(A.multiply(B).sum(axis=1)).ravel().astype(np.float32)


def _idf_table(docs):
    df = Counter()
    for d in docs:
        df.update(set(d.split()))
    n = len(docs) + 1
    return {t: math.log(n / (c + 1)) + 1.0 for t, c in df.items()}, math.log(n) + 1.0


def _weighted_overlap(a_list, b_list, idf, default):
    fa = np.zeros(len(a_list), np.float32)
    fb = np.zeros(len(a_list), np.float32)
    for i, (a, b) in enumerate(zip(a_list, b_list)):
        ta, tb = set(a.split()), set(b.split())
        if not ta or not tb:
            fa[i] = fb[i] = -1
            continue
        sh = ta & tb
        ws = sum(idf.get(t, default) for t in sh)
        fa[i] = ws / sum(idf.get(t, default) for t in ta)
        fb[i] = ws / sum(idf.get(t, default) for t in tb)
    return fa, fb


def _num_close(a, b):
    """True when two digit strings differ by at most one edit (414~415, 271~2716)."""
    return a == b or (len(a) >= 2 and len(b) >= 2 and Levenshtein.distance(a, b) <= 1)


def _num_fuzzy_feats(qn, sn):
    n = len(qn)
    fz = np.full(n, -1, np.float32); lg = np.full(n, -1, np.float32)
    for i, (a, b) in enumerate(zip(qn, sn)):
        if not a or not b:
            continue
        fz[i] = sum(any(_num_close(x, y) for y in b) for x in a) / len(a)
        la = max(a, key=len)
        lg[i] = max(fuzz.ratio(la, y) for y in b) / 100.0
    return fz, lg


def _num_feats(qn, sn):
    n = len(qn)
    shared = np.zeros(n, np.float32); jac = np.zeros(n, np.float32)
    q_in_s = np.zeros(n, np.float32); maxlen = np.zeros(n, np.float32)
    nq = np.zeros(n, np.float32); ns = np.zeros(n, np.float32); conflict = np.zeros(n, np.float32)
    for i, (a, b) in enumerate(zip(qn, sn)):
        sa, sb = set(a), set(b)
        nq[i] = len(sa); ns[i] = len(sb)
        if not sa or not sb:
            jac[i] = q_in_s[i] = -1
            continue
        sh = sa & sb
        shared[i] = len(sh)
        jac[i] = len(sh) / len(sa | sb)
        q_in_s[i] = len(sh) / len(sa)
        maxlen[i] = max((len(x) for x in sh), default=0)
        # a long number present in both lists but different (e.g. two different house numbers)
        la = {x for x in sa if len(x) >= 3}; lb = {x for x in sb if len(x) >= 3}
        conflict[i] = float(bool(la) and bool(lb) and not (la & lb))
    return shared, jac, q_in_s, maxlen, nq, ns, conflict


def _monge_elkan(a_list, b_list):
    """Symmetric Monge-Elkan (Jaro-Winkler inner) on token lists; min of both directions."""
    out = np.full(len(a_list), -1, np.float32)
    jw = JaroWinkler.normalized_similarity
    for i, (a, b) in enumerate(zip(a_list, b_list)):
        ta, tb = a.split(), b.split()
        if not ta or not tb:
            continue
        s1 = sum(max(jw(x, y) for y in tb) for x in ta) / len(ta)
        s2 = sum(max(jw(y, x) for x in ta) for y in tb) / len(tb)
        out[i] = min(s1, s2)
    return out


def _initials_prefix(sq, toks):
    for k in range(1, len(toks)):
        pref = ''.join(t[0] for t in toks[:k]) + toks[k]
        if len(pref) >= 5 and sq.startswith(pref):
            return True
    return False


def _squash_feats(qc, sc):
    """Domain-style names: containment of squashed names and initials+word prefixes
    (DREAMIMPEXPRIVATE.COM, Daempire.Com <- Danita Anderson Empire)."""
    n = len(qc)
    cont = np.zeros(n, np.float32); ini = np.zeros(n, np.float32)
    for i, (a, b) in enumerate(zip(qc, sc)):
        qa, sb = a.replace(' ', ''), b.replace(' ', '')
        if min(len(qa), len(sb)) >= 5 and (qa in sb or sb in qa):
            cont[i] = 1
        if _initials_prefix(qa, b.split()) or _initials_prefix(sb, a.split()):
            ini[i] = 1
    return cont, ini


def _postcode(nums):
    c = [x for x in nums if 5 <= len(x) <= 6]
    return max(c, key=len) if c else ''


def _postcode_feat(qn, sn):
    out = np.full(len(qn), -1, np.float32)
    for i, (a, b) in enumerate(zip(qn, sn)):
        pa, pb = _postcode(a), _postcode(b)
        if pa and pb:
            out[i] = 1.0 if pa == pb else (0.5 if pa[:3] == pb[:3] else 0.0)
    return out


def _rank_within(groups, score):
    """Descending rank (1 = best, ties share the best rank) of score inside each group, plus best-other margin."""
    df = pd.DataFrame({'g': groups, 's': score})
    rank = df.groupby('g')['s'].rank(method='min', ascending=False).to_numpy(np.float32)
    top1 = df.groupby('g')['s'].transform('max').to_numpy(np.float32)
    # second best in group
    tmp = df.sort_values(['g', 's'], ascending=[True, False])
    tmp['r'] = tmp.groupby('g').cumcount()
    sec = tmp[tmp['r'] == 1].set_index('g')['s']
    second = pd.Series(groups).map(sec).fillna(0).to_numpy(np.float32)
    best_other = np.where(score >= top1, second, top1)
    return rank, score - best_other, best_other


def _fit_country_vectorizers(s1, idx):
    v_name = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3), min_df=2, sublinear_tf=True,
                             dtype=np.float32).fit(s1['core'][idx].tolist())
    v_addr = TfidfVectorizer(token_pattern=r'[a-z0-9]+', sublinear_tf=True,
                             dtype=np.float32).fit(s1['addr'][idx].tolist())
    v_combo = TfidfVectorizer(token_pattern=r'[a-z0-9]+', sublinear_tf=True, dtype=np.float32).fit(
        [a + ' ' + b for a, b in zip(s1['core'][idx], s1['addr'][idx])])
    return v_name, v_addr, v_combo


def _transform(vecs, d, idx):
    v_name, v_addr, v_combo = vecs
    return (v_name.transform(d['core'][idx].tolist()).tocsr(),
            v_addr.transform(d['addr'][idx].tolist()).tocsr(),
            v_combo.transform([a + ' ' + b for a, b in zip(d['core'][idx], d['addr'][idx])]).tocsr())


_IDF = {}


def _init_worker(idf_n, dflt_n, idf_a, dflt_a):
    _IDF.update(idf_n=idf_n, dflt_n=dflt_n, idf_a=idf_a, dflt_a=dflt_a)


def _pair_chunk(task):
    """task = (qf, sf, qc, sc, qa, sa, qnums, snums) lists for one chunk of pairs."""
    qf, sf, qc, sc, qa, sa, qnums, snums = task
    F = {}
    kw = dict(workers=1, dtype=np.float32)
    F['full_ratio'] = cpdist(qf, sf, scorer=fuzz.ratio, **kw)
    F['full_tset'] = cpdist(qf, sf, scorer=fuzz.token_set_ratio, **kw)
    F['full_tsort'] = cpdist(qf, sf, scorer=fuzz.token_sort_ratio, **kw)
    F['core_ratio'] = cpdist(qc, sc, scorer=fuzz.ratio, **kw)
    F['core_tset'] = cpdist(qc, sc, scorer=fuzz.token_set_ratio, **kw)
    F['core_partial'] = cpdist(qc, sc, scorer=fuzz.partial_ratio, **kw)
    F['core_jw'] = cpdist(qc, sc, scorer=JaroWinkler.normalized_similarity, **kw)
    F['core_nospace'] = cpdist([x.replace(' ', '') for x in qc], [x.replace(' ', '') for x in sc],
                               scorer=fuzz.partial_ratio, **kw)
    F['addr_tset'] = cpdist(qa, sa, scorer=fuzz.token_set_ratio, **kw)
    F['addr_tsort'] = cpdist(qa, sa, scorer=fuzz.token_sort_ratio, **kw)
    F['addr_partial'] = cpdist(qa, sa, scorer=fuzz.partial_ratio, **kw)
    q_empty = np.array([not a for a in qa])
    for k in ('addr_tset', 'addr_tsort', 'addr_partial'):
        F[k][q_empty] = -1
    (F['num_shared'], F['num_jac'], F['num_q_in_s'], F['num_maxlen'], F['num_nq'], F['num_ns'],
     F['num_conflict']) = _num_feats(qnums, snums)
    F['num_fuzzy'], F['num_long_ratio'] = _num_fuzzy_feats(qnums, snums)
    qa_nn = [' '.join(t for t in x.split() if not t.isdigit()) for x in qa]
    sa_nn = [' '.join(t for t in x.split() if not t.isdigit()) for x in sa]
    F['addr_nonum_tset'] = cpdist(qa_nn, sa_nn, scorer=fuzz.token_set_ratio, **kw)
    F['addr_nonum_tset'][q_empty] = -1
    F['ncore_q_cov'], F['ncore_s_cov'] = _weighted_overlap(qc, sc, _IDF['idf_n'], _IDF['dflt_n'])
    F['addr_q_cov'], F['addr_s_cov'] = _weighted_overlap(qa, sa, _IDF['idf_a'], _IDF['dflt_a'])
    F['first_tok_eq'] = np.array([(a.split()[:1] == b.split()[:1]) for a, b in zip(qc, sc)], np.float32)
    F['core_monge'] = _monge_elkan(qc, sc)
    F['squash_contain'], F['initials_match'] = _squash_feats(qc, sc)
    F['postcode_match'] = _postcode_feat(qnums, snums)
    F['len_q_core'] = np.array([len(x) for x in qc], np.float32)
    F['len_s_core'] = np.array([len(x) for x in sc], np.float32)
    F['ntok_q_addr'] = np.array([len(x.split()) for x in qa], np.float32)
    F['q_empty_addr'] = q_empty.astype(np.float32)
    return pd.DataFrame(F)


def build_features(s1, q, cand, n_workers=1, chunk=100_000, log=None, s_side=True, consumer=None):
    """s1/q: dicts of numpy object arrays (full, core, addr, nums, country, raw_name, id).
    cand: dict with q_idx, s1_idx. Returns a float32 DataFrame, one row per pair.
    Memory-safe: each record is vectorised once; pairs are processed in chunks."""
    qi_all, si_all = cand['q_idx'], cand['s1_idx']
    n = len(qi_all)
    cos = {k: np.zeros(n, np.float32) for k in ('cos_name', 'cos_addr', 'cos_combo')}
    for c in np.unique(s1['country']):
        pm = np.where(s1['country'][si_all] == c)[0]
        if len(pm) == 0:
            continue
        s_ix = np.where(s1['country'] == c)[0]
        vecs = _fit_country_vectorizers(s1, s_ix)
        uq = np.unique(qi_all[pm]); us = np.unique(si_all[pm])
        QM = _transform(vecs, q, uq); SM = _transform(vecs, s1, us)
        rq = np.searchsorted(uq, qi_all[pm]); rs = np.searchsorted(us, si_all[pm])
        for st in range(0, len(pm), chunk):
            sl = slice(st, st + chunk)
            for key, A, B in zip(('cos_name', 'cos_addr', 'cos_combo'), QM, SM):
                cos[key][pm[sl]] = _rowdot(A[rq[sl]], B[rs[sl]])
        del QM, SM
        if log: log(f'cosines done for {c}')
    # ---------- cheap per-pair base columns + competition features (computed for ALL pairs) ----------
    native = np.array([any(ord(ch) > 0x024F for ch in x) for x in q['raw_name']], np.float32)
    is_s3 = np.array([x.startswith('S3-') for x in q['id']], np.float32)
    B = dict(cos)
    B['q_native'] = native[qi_all]
    B['q_is_s3'] = is_s3[qi_all]
    comb = B['cos_combo'] + 0.5 * B['cos_name'] + 0.5 * B['cos_addr']
    B['blend'] = comb
    B['q_rank'], B['q_margin'], B['q_bestother'] = _rank_within(qi_all, comb)
    if s_side:
        B['s_rank'], B['s_margin'], _ = _rank_within(si_all, comb)
    B['q_ncand'] = pd.Series(qi_all).map(pd.Series(qi_all).value_counts()).to_numpy(np.float32)
    if s_side:
        B['s_ncand'] = pd.Series(si_all).map(pd.Series(si_all).value_counts()).to_numpy(np.float32)
    B['qn_rank'], B['qn_margin'], _ = _rank_within(qi_all, B['cos_name'])
    B['qa_rank'], B['qa_margin'], _ = _rank_within(qi_all, B['cos_addr'])
    B = {k: np.asarray(v, np.float32) for k, v in B.items()}
    if log: log('base + competition features done')

    idf_n, dflt_n = _idf_table(s1['core'].tolist())
    idf_a, dflt_a = _idf_table(s1['addr'].tolist())

    def tasks():
        for st in range(0, n, chunk):
            a, b = qi_all[st:st + chunk], si_all[st:st + chunk]
            yield (q['full'][a].tolist(), s1['full'][b].tolist(), q['core'][a].tolist(), s1['core'][b].tolist(),
                   q['addr'][a].tolist(), s1['addr'][b].tolist(), q['nums'][a].tolist(), s1['nums'][b].tolist())

    parts = []
    state = {'off': 0}

    def handle(part):
        st = state['off']; en = st + len(part); state['off'] = en
        for kk, v in B.items():
            part[kk] = v[st:en]
        part = part.astype(np.float32)
        if consumer is not None:
            consumer(st, en, part)          # streaming mode: nothing is kept in memory
        else:
            parts.append(part)
        if log and (en // chunk) % 20 == 0: log(f'pair features {en}/{n}')

    workers = max(1, n_workers if n_workers and n_workers > 0 else 1)
    if workers == 1:
        _init_worker(idf_n, dflt_n, idf_a, dflt_a)
        for t in tasks():
            handle(_pair_chunk(t))
    else:
        with Pool(workers, initializer=_init_worker, initargs=(idf_n, dflt_n, idf_a, dflt_a)) as pool:
            for part in pool.imap(_pair_chunk, tasks()):
                handle(part)
    if consumer is not None:
        return None
    X = pd.concat(parts, ignore_index=True)
    return X
