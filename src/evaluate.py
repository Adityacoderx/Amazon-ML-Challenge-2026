"""Exact competition metric and decision rules."""
import numpy as np
import pandas as pd


def f05(pred, true):
    """F_0.5 for one Source-1 entity; singleton rules as in the challenge."""
    if not true:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0
    tp = len(pred & true)
    if tp == 0:
        return 0.0
    p = tp / len(pred)
    r = tp / len(true)
    return 1.25 * p * r / (0.25 * p + r)


def macro_f05(pred_map, true_map, s1_ids):
    return float(np.mean([f05(pred_map.get(s, set()), true_map.get(s, set())) for s in s1_ids]))


def decode(q_idx, s1_idx, prob, thr, s1_ids, q_ids, margin=0.0):
    """Each Source-2/3 record joins at most one Source-1 entity: its arg-max candidate,
    kept only when prob >= thr (and beats the runner-up by `margin`)."""
    df = pd.DataFrame({'q': q_idx, 's': s1_idx, 'p': prob})
    df = df.sort_values(['q', 'p'], ascending=[True, False])
    df['r'] = df.groupby('q').cumcount()
    best = df[df['r'] == 0].set_index('q')
    second = df[df['r'] == 1].set_index('q')['p']
    best['p2'] = second.reindex(best.index).fillna(0.0)
    keep = best[(best['p'] >= thr) & (best['p'] - best['p2'] >= margin)]
    out = {}
    for q, s in zip(keep.index.to_numpy(), keep['s'].to_numpy()):
        out.setdefault(s1_ids[s], set()).add(q_ids[q])
    return out
