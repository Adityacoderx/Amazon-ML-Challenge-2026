"""Stage 1 - normalise, block, build features and train / apply the LightGBM pair scorer (CPU).

    python3 src/run_pipeline.py --data dataset --out output_stage1 --work work --threads 8 --train-query-frac 0.25

Reads dataset/train/{train_source1,2,3,train_ground_truth}.tsv and dataset/test/test_source{1,2,3}.tsv.
Writes work/oof_artifacts.npz and work/test_artifacts.npz (candidate pairs + LightGBM probabilities),
which stage 2 (er_boost.py) consumes, plus a LightGBM-only submission in --out (not the final result).
Only the provided training data is used (no external data / APIs).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import lightgbm as lgb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import normalize as N  # noqa: E402
from blocking import generate_candidates  # noqa: E402
from build_translit import build as build_translit  # noqa: E402
from evaluate import decode, macro_f05  # noqa: E402
from features import build_features  # noqa: E402

T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


# ----------------------------------------------------------------------------- IO
def read_source(path):
    ids, names, addrs, ctry = [], [], [], []
    with open(path, encoding='utf-8') as f:
        next(f)
        for line in f:
            p = line.rstrip('\n').split('\t')
            if not p[0]:
                continue
            p += [''] * (4 - len(p))
            ids.append(p[0]); names.append(p[1]); addrs.append(p[2]); ctry.append(p[3])
    return {'id': np.array(ids, object), 'raw_name': np.array(names, object),
            'raw_addr': np.array(addrs, object), 'country': np.array(ctry, object)}


def concat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def _init(table):
    N.set_translit(table)


def _norm_chunk(rows):
    return [N.norm_record(n, a, c) for n, a, c in rows]


def normalise(d, table, workers):
    rows = list(zip(d['raw_name'], d['raw_addr'], d['country']))
    step = 50_000
    chunks = [rows[i:i + step] for i in range(0, len(rows), step)]
    with Pool(workers, initializer=_init, initargs=(table,)) as pool:
        res = [r for part in pool.map(_norm_chunk, chunks) for r in part]
    for j, key in enumerate(('full', 'core', 'addr', 'nums')):
        arr = np.empty(len(res), object)
        arr[:] = [r[j] for r in res]
        d[key] = arr
    return d


def load_split(data, split, table, workers):
    s1 = read_source(f'{data}/{split}/{split}_source1.tsv')
    q = concat(read_source(f'{data}/{split}/{split}_source2.tsv'),
               read_source(f'{data}/{split}/{split}_source3.tsv'))
    return normalise(s1, table, workers), normalise(q, table, workers)


def load_gt(path):
    gt = {}
    with open(path, encoding='utf-8') as f:
        next(f)
        for line in f:
            s1, _, rest = line.rstrip('\n').partition('\t')
            gt[s1] = {x for x in rest.split(',') if x}
    return gt


def write_lists(path, header, s1_ids, s1_idx, q_ids, q_idx):
    """One row per Source-1 entity (empty list allowed), comma-joined IDs, TAB separated."""
    order = np.argsort(s1_idx, kind='stable')
    s_sorted, q_sorted = s1_idx[order], q_idx[order]
    bounds = np.searchsorted(s_sorted, np.arange(len(s1_ids) + 1))
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(header + '\n')
        for i, sid in enumerate(s1_ids):
            ids = q_ids[q_sorted[bounds[i]:bounds[i + 1]]]
            f.write(sid + '\t' + ','.join(dict.fromkeys(ids)) + '\n')


# ----------------------------------------------------------------------------- model
PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=255, min_data_in_leaf=200,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0,
              max_bin=127, verbose=-1)


def main():
    os.makedirs(ARGS.work, exist_ok=True)
    os.makedirs(ARGS.out, exist_ok=True)
    W = ARGS.work
    # 1. transliteration table learned from training pairs only
    tpath = f'{W}/translit.json'
    if not os.path.exists(tpath):
        build_translit(f'{ARGS.data}/train', tpath)
    table = json.load(open(tpath, encoding='utf-8'))
    N.set_translit(table)
    log(f'translit entries: {len(table)}')

    # 2. load + normalise
    tr_s1, tr_q = load_split(ARGS.data, 'train', table, ARGS.threads)
    # training sample = ALL records of a hashed subset of Source-1 entities (+ the same share of
    # unmatched distractors). The full Source-1 index is kept, so every record still competes
    # against the complete entity pool, and per-entity F0.5 on OOF is measured on complete truth.
    gt = load_gt(f'{ARGS.data}/train/train_ground_truth.tsv')
    owner = {m: s for s, ms in gt.items() for m in ms}

    def hsel(x):
        return int(hashlib.md5(x.encode()).hexdigest()[:8], 16) % 1000 < ARGS.train_query_frac * 1000
    s1_sampled = np.array([hsel(x) for x in tr_s1['id']])
    sampled_set = set(tr_s1['id'][s1_sampled].tolist())
    if ARGS.train_query_frac < 1.0:
        keep = np.array([(owner[x] in sampled_set) if x in owner else hsel(x) for x in tr_q['id']])
        tr_q = {kk: v[keep] for kk, v in tr_q.items()}
    log(f'train S1={len(tr_s1["id"])} S2/3 (sampled)={len(tr_q["id"])}')

    # 3. blocking
    k = {'name': ARGS.k_name, 'addr': ARGS.k_addr, 'combo': ARGS.k_combo}
    c_tr = generate_candidates(tr_s1, tr_q, k=k, n_threads=ARGS.threads, keep=ARGS.keep, key_per_q=ARGS.key_per_q, log=log)
    log(f'train candidates: {len(c_tr["q_idx"])}')
    s1pos = {e: i for i, e in enumerate(tr_s1['id'])}
    own = np.array([s1pos.get(owner.get(x, ''), -1) for x in tr_q['id']])
    y = (own[c_tr['q_idx']] == c_tr['s1_idx']).astype(np.int8)
    found = np.zeros(len(tr_q['id']), bool); found[c_tr['q_idx'][y == 1]] = True
    log(f'train blocking recall: {found[own >= 0].mean():.4f}')

    # 4. train features + model (2-fold by Source-1 entity -> honest OOF)
    X_tr = build_features(tr_s1, tr_q, c_tr, n_workers=ARGS.threads, log=log, s_side=False)
    names = list(X_tr.columns); X_tr = X_tr.to_numpy(np.float32)
    del c_tr['sc_name'], c_tr['sc_addr'], c_tr['sc_combo']
    fold = np.array([int(hashlib.md5(x.encode()).hexdigest()[:8], 16) % 2 for x in tr_s1['id']], np.int8)[c_tr['s1_idx']]
    params = dict(PARAMS, num_threads=ARGS.threads)
    oof = np.zeros(len(y), np.float32); models = []
    for f in (0, 1):
        tr = fold != f
        m = lgb.train(params, lgb.Dataset(X_tr[tr], y[tr], feature_name=names), num_boost_round=ARGS.rounds)
        oof[fold == f] = m.predict(X_tr[fold == f], num_threads=ARGS.threads)
        m.save_model(f'{W}/lgb_fold{f}.txt'); models.append(m)
        log(f'fold {f} trained')

    # 5. threshold: exact macro F0.5 on OOF over the sampled Source-1 entities (complete truth)
    ids = sorted(sampled_set)
    best = (0.0, 0.8)
    for thr in np.arange(0.40, 0.96, 0.05):
        pred = decode(c_tr['q_idx'], c_tr['s1_idx'], oof, thr, tr_s1['id'], tr_q['id'])
        sc = macro_f05({kk: v for kk, v in pred.items() if kk in sampled_set}, gt, ids)
        log(f'  thr {thr:.2f}: OOF macro F0.5 = {sc:.5f}')
        best = max(best, (sc, round(float(thr), 2)))
    thr = ARGS.threshold if ARGS.threshold > 0 else best[1]
    log(f'BEST OOF macro F0.5 = {best[0]:.5f} at thr {best[1]} -> using thr {thr}')
    json.dump({'oof_macro_f05': best[0], 'threshold': thr, 'features': names}, open(f'{W}/metrics.json', 'w'), indent=1)
    np.savez_compressed(f'{W}/oof_artifacts.npz', q_idx=c_tr['q_idx'], s1_idx=c_tr['s1_idx'], y=y, p=oof,
                        s1_ids=tr_s1['id'].astype(str), q_ids=tr_q['id'].astype(str),
                        q_empty=np.array([not a for a in tr_q['addr']]), q_country=tr_q['country'].astype(str),
                        s1_sampled=s1_sampled)
    del X_tr, oof, c_tr, tr_q, tr_s1

    # 6. test (loaded only now to keep peak memory low): blocking -> features -> fold-averaged probability -> decode
    te_s1, te_q = load_split(ARGS.data, 'test', table, ARGS.threads)
    log(f'test S1={len(te_s1["id"])} S2/3={len(te_q["id"])}')
    c_te = generate_candidates(te_s1, te_q, k=k, n_threads=ARGS.threads, keep=ARGS.keep, key_per_q=ARGS.key_per_q, log=log)
    log(f'test candidates: {len(c_te["q_idx"])}')
    p_te = np.zeros(len(c_te['q_idx']), np.float32)

    def consume(st, en, part):  # predict each feature chunk immediately (memory-safe)
        Xc = part[names].to_numpy(np.float32)
        p_te[st:en] = sum(m.predict(Xc, num_threads=ARGS.threads) for m in models) / len(models)
    build_features(te_s1, te_q, c_te, n_workers=ARGS.threads, log=log, s_side=False, consumer=consume)
    np.savez_compressed(f'{W}/test_artifacts.npz', q_idx=c_te['q_idx'], s1_idx=c_te['s1_idx'], p=p_te,
                        s1_ids=te_s1['id'].astype(str), q_ids=te_q['id'].astype(str),
                        q_empty=np.array([not a for a in te_q['addr']]), q_country=te_q['country'].astype(str))
    pred = decode(c_te['q_idx'], c_te['s1_idx'], p_te, thr, te_s1['id'], te_q['id'])

    # 7. write outputs (every test Source-1 entity gets exactly one row)
    q_pos = {e: i for i, e in enumerate(te_q['id'])}
    s_pos = {e: i for i, e in enumerate(te_s1['id'])}
    ms, mq = [], []
    for s, qs in pred.items():
        for x in qs:
            ms.append(s_pos[s]); mq.append(q_pos[x])
    write_lists(f'{ARGS.out}/matching_results.tsv', 'source1_entity_id\tmatched_entity_ids',
                te_s1['id'], np.array(ms, np.int64), te_q['id'], np.array(mq, np.int64))
    write_lists(f'{ARGS.out}/candidate_pairs.tsv', 'source1_entity_id\tcandidate_entity_ids',
                te_s1['id'], c_te['s1_idx'], te_q['id'], c_te['q_idx'])
    log(f'outputs written: {len(mq)} matches for {len(pred)} of {len(te_s1["id"])} entities')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset')
    ap.add_argument('--out', default='output')
    ap.add_argument('--work', default='work')
    ap.add_argument('--threads', type=int, default=os.cpu_count())
    ap.add_argument('--k-name', type=int, default=3)
    ap.add_argument('--k-addr', type=int, default=3)
    ap.add_argument('--k-combo', type=int, default=10)
    ap.add_argument('--keep', type=int, default=8, help='max candidates kept per record after pre-filter')
    ap.add_argument('--rounds', type=int, default=800)
    ap.add_argument('--key-per-q', type=int, default=4, help='extra candidates per record from rare-key channels')
    ap.add_argument('--train-query-frac', type=float, default=0.25,
                    help='fraction of training S2/S3 records used for model training')
    ap.add_argument('--threshold', type=float, default=0.0, help='override the OOF-tuned threshold')
    ARGS = ap.parse_args()
    main()
