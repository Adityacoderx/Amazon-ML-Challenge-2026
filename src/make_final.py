"""Stage 3 - final decision and the two output files (our leaderboard submission, public LB 0.979038).

score(record, entity) = 0.5 * LightGBM probability + 0.5 * sigmoid(mean logit of the two cross-encoders)
Each Source-2/3 record joins its highest-scoring candidate entity if score >= 0.65 (one record -> at most
one entity). The same rule is used for every country (country is an open set; nothing is hard-coded).

candidate_pairs.tsv = exactly the pairs the final model scores: for every record, its top-4 stage-1
candidates with LightGBM probability >= 0.003 (selected by `er_boost.py prep`, written here).

Usage (after `er_boost.py prep` and `er_boost.py ce`):
    python3 src/make_final.py --work boost --out output
    python3 src/make_final.py --work boost --out output --cands-only     # only candidate_pairs.tsv (no GPU stage needed)
"""
import argparse
import os
import pickle

import numpy as np

import er_boost as E

ap = argparse.ArgumentParser()
ap.add_argument('--work', default='boost', help='work folder of er_boost.py')
ap.add_argument('--out', default='output')
ap.add_argument('--w-lgb', type=float, default=0.5, help='weight of the LightGBM probability')
ap.add_argument('--thr', type=float, default=0.65, help='decision threshold')
ap.add_argument('--cands-only', action='store_true', help='write only candidate_pairs.tsv')
ap.add_argument('--test', default=None, help='work/test_artifacts.npz (default: the path recorded by er_boost.py prep)')
a = ap.parse_args()

P = np.load(f'{a.work}/prep_test.npz', allow_pickle=True)
q, e, lt = P['pq'], P['pe'], P['lgb_p'].astype(np.float32)
Z = np.load(a.test or pickle.load(open(f'{a.work}/paths.pkl', 'rb'))['test'], allow_pickle=True)
s1_ids, q_ids = Z['s1_ids'], Z['q_ids']
os.makedirs(a.out, exist_ok=True)

E.write_lists(f'{a.out}/candidate_pairs.tsv', 'source1_entity_id\tcandidate_entity_ids', s1_ids, e, q_ids, q)
E.log(f'candidate_pairs.tsv: {len(q):,} pairs = {len(q) / len(s1_ids):.2f} per Source-1 entity '
      f'(stage-1 blocking had {len(Z["q_idx"]):,})')

if not a.cands_only:
    c0, c1 = np.load(f'{a.work}/ce_test_f0.npy'), np.load(f'{a.work}/ce_test_f1.npy')
    with np.errstate(all='ignore'):
        ce = np.nanmean(np.stack([c0, c1]), axis=0)
    ce_p = 1.0 / (1.0 + np.exp(-np.nan_to_num(ce, nan=-20.0)))
    score = (a.w_lgb * lt + (1 - a.w_lgb) * ce_p).astype(np.float32)
    am = E.argmax_pairs(q, score)
    am = am[score[am] >= a.thr]
    E.write_lists(f'{a.out}/matching_results.tsv', 'source1_entity_id\tmatched_entity_ids', s1_ids, e[am], q_ids, q[am])
    E.log(f'matching_results.tsv: {len(am):,} matches for {len(np.unique(e[am])):,} of {len(s1_ids):,} entities '
          f'(our leaderboard file had 5,736,613)')
if not a.cands_only:
    E.log(f'done - check with: python3 src/validate_outputs.py --matching {a.out}/matching_results.tsv '
          f'--candidate {a.out}/candidate_pairs.tsv --test-dir dataset/test')
