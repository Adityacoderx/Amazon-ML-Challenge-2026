"""Rare-key blocking channels (cheap inverted-index joins, complementary to TF-IDF).

Keys per record (built from normalised fields):
  H  house number (+ same number with last digit dropped, for 414~415 / 271~2716)
     combined with each of the 2 rarest non-numeric address tokens
  N  pair of the 2 rarest core-name tokens (order-free)
  S  squashed core name (no spaces) and its 8-char prefix (domain-style names)
Blocks larger than `max_block` Source-1 entities are purged (uninformative keys).
"""
import numpy as np
from collections import Counter, defaultdict


def token_df(texts):
    df = Counter()
    for t in texts:
        df.update(set(t.split()))
    return df


def record_keys(core, addr, nums, df_core, df_addr):
    keys = set()
    atoks = [t for t in addr.split() if not t.isdigit() and len(t) >= 3]
    atoks = sorted(set(atoks), key=lambda t: (df_addr.get(t, 0), t))[:2]
    nvals = set()
    for n in nums:
        if len(n) >= 2:
            nvals.add(n)
            if len(n) >= 3:
                nvals.add(n[:-1])
    for n in nvals:
        for t in atoks:
            keys.add('H' + n + '|' + t)
    ctoks = sorted(set(core.split()), key=lambda t: (df_core.get(t, 0), t))
    if len(ctoks) >= 2:
        a, b = sorted(ctoks[:2])
        keys.add('N' + a + '|' + b)
    sq = core.replace(' ', '')
    if len(sq) >= 6:
        keys.add('S' + sq)
        keys.add('P' + sq[:8])
    return keys


def key_candidates(s1, q, si, qi, df_core, df_addr, max_block=50, per_q=4):
    """Return (q_idx, s1_idx, hits) for the top `per_q` S1 entities per record by number
    of shared rare keys."""
    index = defaultdict(list)
    for i in si:
        for k in record_keys(s1['core'][i], s1['addr'][i], s1['nums'][i], df_core, df_addr):
            index[k].append(i)
    index = {k: v for k, v in index.items() if len(v) <= max_block}
    oq, os_, oh = [], [], []
    for j in qi:
        c = Counter()
        for k in record_keys(q['core'][j], q['addr'][j], q['nums'][j], df_core, df_addr):
            lst = index.get(k)
            if lst:
                c.update(lst)
        for s, h in c.most_common(per_q):
            oq.append(j); os_.append(s); oh.append(h)
    return np.array(oq, np.int64), np.array(os_, np.int64), np.array(oh, np.float32)
