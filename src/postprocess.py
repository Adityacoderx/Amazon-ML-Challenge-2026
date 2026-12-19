"""Decoder tuning on saved out-of-fold predictions; applies the best decoder to test.

    python src/postprocess.py --work work --data dataset --out output

Decoders compared on OOF (exact macro F0.5, truth restricted to the sampled training records):
  * threshold      : record joins its arg-max entity if p >= t
  * expected-F0.5  : per Source-1 entity choose the top-k of its arg-max records that maximises
                     E[F0.5] under Bernoulli(p) outcomes (+ Poisson(lam) unseen matches);
                     k = 0 protects likely singletons automatically
Both optionally shrink p for empty-address records (factor alpha). Probabilities are first
isotonic-calibrated on OOF. No re-run of blocking / features is needed.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import macro_f05  # noqa: E402


def argmax_groups(q_idx, s1_idx, p):
    """Arg-max entity per record, then records grouped by entity, sorted by p desc."""
    o = np.lexsort((-p, q_idx))
    q, s, pp = q_idx[o], s1_idx[o], p[o]
    first = np.r_[True, q[1:] != q[:-1]]
    q, s, pp = q[first], s[first], pp[first]
    o = np.lexsort((-pp, s))
    return q[o], s[o], pp[o]


def decode_threshold(q, s, p, thr):
    m = p >= thr
    return q[m], s[m]


def decode_expf(q, s, p, lam, S=64, cap=12, seed=0, batch=40_000):
    rng = np.random.default_rng(seed)
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    ends = np.r_[starts[1:], len(s)]
    sizes = np.minimum(ends - starts, cap)
    kstar = np.zeros(len(starts), np.int64)
    ar = np.arange(cap)
    for b in range(0, len(starts), batch):
        st, sz = starts[b:b + batch], sizes[b:b + batch]
        n = len(st)
        valid = ar[None, :] < sz[:, None]
        P = np.zeros((n, cap), np.float32)
        P[valid] = p[(st[:, None] + ar[None, :])[valid]]
        Y = rng.random((n, S, cap), dtype=np.float32) < P[:, None, :]
        T = Y.sum(2) + (rng.poisson(lam, size=(n, S)) if lam > 0 else 0)
        TP = np.cumsum(Y, axis=2, dtype=np.float32)
        k = np.arange(1, cap + 1, dtype=np.float32)[None, None, :]
        Tf = T[:, :, None].astype(np.float32)
        F = np.where(Tf > 0, 1.25 * TP / (0.25 * Tf + k), 0.0).mean(1)
        EF = np.concatenate([(T == 0).mean(1)[:, None], F], axis=1)
        EF[np.arange(cap + 1)[None, :] > sz[:, None]] = -1
        kstar[b:b + batch] = EF.argmax(1)
    pos = np.arange(len(s)) - np.repeat(starts, ends - starts)
    keep = pos < np.repeat(kstar, ends - starts)
    return q[keep], s[keep]


def to_map(q, s, s1_ids, q_ids):
    out = {}
    for a, b in zip(s.tolist(), q.tolist()):
        out.setdefault(s1_ids[a], set()).add(q_ids[b])
    return out


def run(work, data, out, write=True):
    A = np.load(f'{work}/oof_artifacts.npz', allow_pickle=True)
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(A['p'], A['y'])
    sampled = set(A['s1_ids'][A['s1_sampled']].tolist())
    gt = {}
    with open(f'{data}/train/train_ground_truth.tsv', encoding='utf-8') as f:
        next(f)
        for line in f:
            s, _, rest = line.rstrip('\n').partition('\t')
            if s in sampled:
                gt[s] = {x for x in rest.split(',') if x}
    ids = sorted(sampled)

    def score(qq, ss, ids1, idsq):
        pred = {k: v for k, v in to_map(qq, ss, ids1, idsq).items() if k in sampled}
        return macro_f05(pred, gt, ids)

    def variant(Z, kind, par, alpha):
        p = iso.predict(Z['p']).astype(np.float32)
        p = np.where(Z['q_empty'][Z['q_idx']], p * alpha, p)
        q, s, pp = argmax_groups(Z['q_idx'], Z['s1_idx'], p)
        return decode_threshold(q, s, pp, par) if kind == 'thr' else decode_expf(q, s, pp, par)

    results = []
    for alpha in (1.0, 0.9, 0.8):
        for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
            qq, ss = variant(A, 'thr', thr, alpha)
            results.append((score(qq, ss, A['s1_ids'], A['q_ids']), 'thr', thr, alpha))
        for lam in (0.0, 0.1, 0.3):
            qq, ss = variant(A, 'expf', lam, alpha)
            results.append((score(qq, ss, A['s1_ids'], A['q_ids']), 'expf', lam, alpha))
        print(f'alpha {alpha} done; best so far {max(results)}', flush=True)
    results.sort(reverse=True)
    for r in results[:8]:
        print('  OOF macro F0.5 = %.5f  decoder=%s par=%s alpha=%s' % r, flush=True)
    best = results[0]
    json.dump({'best': list(best), 'top': [list(r) for r in results[:8]]}, open(f'{work}/decoder.json', 'w'), indent=1)
    if not write:
        return best
    T = np.load(f'{work}/test_artifacts.npz', allow_pickle=True)
    qq, ss = variant(T, best[1], best[2], best[3])
    s1_ids, q_ids = T['s1_ids'], T['q_ids']
    os.makedirs(out, exist_ok=True)

    def write_lists(path, header, si, qi):
        order = np.argsort(si, kind='stable')
        s_sorted, q_sorted = si[order], qi[order]
        bounds = np.searchsorted(s_sorted, np.arange(len(s1_ids) + 1))
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(header + '\n')
            for i, sid in enumerate(s1_ids):
                ids = q_ids[q_sorted[bounds[i]:bounds[i + 1]]]
                f.write(sid + '\t' + ','.join(dict.fromkeys(ids.tolist())) + '\n')
    write_lists(f'{out}/matching_results.tsv', 'source1_entity_id\tmatched_entity_ids', ss, qq)
    write_lists(f'{out}/candidate_pairs.tsv', 'source1_entity_id\tcandidate_entity_ids', T['s1_idx'], T['q_idx'])
    print(f'wrote outputs with decoder {best[1:]}: {len(qq)} matches', flush=True)
    return best


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default='work')
    ap.add_argument('--data', default='dataset')
    ap.add_argument('--out', default='output')
    a = ap.parse_args()
    run(a.work, a.data, a.out)
