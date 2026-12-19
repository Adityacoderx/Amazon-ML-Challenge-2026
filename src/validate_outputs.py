"""Check the two output files against the submission rules and print summary statistics.

    python3 src/validate_outputs.py --matching output/matching_results.tsv \
        --candidate output/candidate_pairs.tsv [--test-dir dataset/test] [--json report.json]

Checks
  1. both headers are exactly as specified
  2. no Source-1 entity appears twice, no record is listed twice inside a row
  3. one record -> at most one Source-1 entity in matching_results.tsv
  4. every matched pair is also a candidate pair (matching is a subset of candidate_pairs)
  5. with --test-dir: every id exists in the test files and every pair stays inside one country
Exit code 0 = all checks passed, 1 = at least one failed.
"""
import argparse
import json
import re
import sys
from collections import Counter

import numpy as np

HEAD_M = 'source1_entity_id\tmatched_entity_ids'
HEAD_C = 'source1_entity_id\tcandidate_entity_ids'
_ID = re.compile(r'^S([123])-(\d{1,9})$')


class Codes:
    """Map ids to int64: 'S<k>-<n>' -> k * 1e9 + n (fast path), anything else -> dictionary code."""

    def __init__(self):
        self.extra = {}

    def __call__(self, s):
        m = _ID.match(s)
        if m:
            return int(m.group(1)) * 1_000_000_000 + int(m.group(2))
        return -1 - self.extra.setdefault(s, len(self.extra))


def read_lists(path, header, codes):
    ent, rec, row_ids = [], [], []
    problems = Counter()
    with open(path, encoding='utf-8') as f:
        first = f.readline().rstrip('\r\n')
        if first != header:
            problems[f'header is {first!r}, expected {header!r}'] += 1
        for line in f:
            s, _, rest = line.rstrip('\r\n').partition('\t')
            if not s:
                problems['empty source1_entity_id'] += 1
                continue
            e = codes(s)
            row_ids.append(e)
            if not rest:
                continue
            ids = rest.split(',')
            if len(set(ids)) != len(ids):
                problems['record listed twice in one row'] += 1
            ent.extend([e] * len(ids))
            rec.extend(codes(x) for x in ids)
    row_ids = np.asarray(row_ids, np.int64)
    n_dup_rows = len(row_ids) - len(np.unique(row_ids))
    if n_dup_rows:
        problems['Source-1 entity appears in more than one row'] += n_dup_rows
    return np.asarray(ent, np.int64), np.asarray(rec, np.int64), row_ids, problems


def pair_keys(ent, rec):
    return ent.astype(np.int64) * 4_000_000_001 + rec.astype(np.int64)


def per_entity_hist(ent, row_ids, cap):
    _, cnt = np.unique(ent, return_counts=True)
    zero = len(np.setdiff1d(row_ids, ent))
    h = {'0': int(zero)}
    for k in range(1, cap):
        h[str(k)] = int((cnt == k).sum())
    h[f'{cap}+'] = int((cnt >= cap).sum())
    return h, cnt


def read_test(test_dir, codes):
    country = {}
    for k in (1, 2, 3):
        with open(f'{test_dir}/test_source{k}.tsv', encoding='utf-8', errors='replace') as f:
            next(f)
            for line in f:
                p = line.rstrip('\r\n').split('\t')
                country[codes(p[0])] = p[3] if len(p) > 3 else ''
    return country


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--matching', default='output/matching_results.tsv')
    ap.add_argument('--candidate', default='output/candidate_pairs.tsv')
    ap.add_argument('--test-dir', default=None, help='folder with test_source{1,2,3}.tsv (optional checks)')
    ap.add_argument('--json', default=None, help='also write the report as JSON')
    a = ap.parse_args(argv)

    codes = Codes()
    me, mr, m_rows, pm = read_lists(a.matching, HEAD_M, codes)
    ce, cr, c_rows, pc = read_lists(a.candidate, HEAD_C, codes)
    checks = {}
    checks['matching_results.tsv format'] = sorted(pm) or 'ok'
    checks['candidate_pairs.tsv format'] = sorted(pc) or 'ok'

    multi = len(mr) - len(np.unique(mr))
    checks['one record -> at most one entity'] = 'ok' if multi == 0 else f'{multi:,} records matched more than once'
    mk, ck = pair_keys(me, mr), np.unique(pair_keys(ce, cr))
    outside = int((~np.isin(mk, ck, assume_unique=False)).sum())
    checks['matching subset of candidates'] = 'ok' if outside == 0 else f'{outside:,} matched pairs are not candidates'

    if a.test_dir:
        country = read_test(a.test_dir, codes)
        ids = np.unique(np.r_[m_rows, c_rows, mr, cr])
        unknown = int(sum(1 for x in ids.tolist() if x not in country))
        checks['all ids exist in the test files'] = 'ok' if unknown == 0 else f'{unknown:,} unknown ids'
        s1_test = sum(1 for x in country if 1_000_000_000 <= x < 2_000_000_000)
        checks['Source-1 rows written'] = f'{len(m_rows):,} of {s1_test:,} test entities have a row'
        cross = int(sum(country.get(e) != country.get(r) for e, r in zip(ce.tolist(), cr.tolist())))
        checks['candidate pairs inside one country'] = 'ok' if cross == 0 else f'{cross:,} cross-country pairs'

    m_hist, m_cnt = per_entity_hist(me, m_rows, 8)
    c_hist, c_cnt = per_entity_hist(ce, c_rows, 10)
    src = lambda r: {f'S{k}': int(((r >= k * 10**9) & (r < (k + 1) * 10**9)).sum()) for k in (2, 3)}  # noqa: E731
    n_ent = len(np.unique(np.r_[m_rows, c_rows]))
    stats = {
        'source1_rows': int(n_ent),
        'matched_pairs': int(len(mr)),
        'matched_pairs_by_source': src(mr),
        'entities_with_a_match': int(len(m_cnt)),
        'matches_per_matched_entity_mean': round(float(m_cnt.mean()), 3) if len(m_cnt) else 0.0,
        'matches_per_entity_histogram': m_hist,
        'candidate_pairs': int(len(cr)),
        'candidate_pairs_per_source1_entity': round(len(cr) / max(n_ent, 1), 3),
        'distinct_records_in_candidates': int(len(np.unique(cr))),
        'candidates_per_entity_histogram': c_hist,
        'share_of_candidate_pairs_matched': round(len(mr) / max(len(cr), 1), 4),
    }
    ok = all(v == 'ok' or k == 'Source-1 rows written' for k, v in checks.items())
    print('CHECKS')
    for k, v in checks.items():
        print(f'  {k:38s} {v}')
    print('STATISTICS')
    for k, v in stats.items():
        print(f'  {k:38s} {v}')
    print('RESULT:', 'all checks passed' if ok else 'FAILED')
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(dict(checks=checks, stats=stats, passed=ok), f, indent=2)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
