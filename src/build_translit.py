"""Learn a transliteration dictionary from the TRAINING ground truth only.

Many Source-2/3 Indian names are written in a native script (Devanagari,
Telugu, ...). anyascii romanises them phonetically ("international" ->
"imtrnesnl"), which string similarity cannot link back to the English Source-1
name. For every training pair where the Source-1 name is Latin and the matched
record's name is native script, we romanise the native name and align tokens
position-by-position (the generator transliterates word-by-word). Frequent,
consistent alignments become a lookup table applied during normalisation.

Uses only train_source*.tsv and train_ground_truth.tsv (no external data).
"""
import collections
import json
import sys

import numpy as np
from anyascii import anyascii


def _iid(s):
    return int(s[3:])


def _is_native(s):
    return any(ord(c) > 0x024F for c in s)  # beyond Latin Extended


def _tokens(s):
    s = anyascii(s).lower()
    out = []
    for t in ''.join(c if c.isalnum() else ' ' for c in s).split():
        out.append(t)
    return out


def build(train_dir, out_path, min_count=3, min_share=0.6):
    # child (S2 positive / S3 negative) -> parent S1
    ch, pa = [], []
    with open(f'{train_dir}/train_ground_truth.tsv', encoding='utf-8') as f:
        next(f)
        for line in f:
            s1, _, rest = line.rstrip('\n').partition('\t')
            p = _iid(s1)
            for x in rest.split(','):
                if x:
                    v = _iid(x)
                    ch.append(v if x[1] == '2' else -v)
                    pa.append(p)
    ch = np.array(ch, dtype=np.int64)
    pa = np.array(pa, dtype=np.int64)
    o = np.argsort(ch)
    ch, pa = ch[o], pa[o]
    del o

    native = []  # (owner_s1, token list)
    for src, sg in (('train_source2', 1), ('train_source3', -1)):
        with open(f'{train_dir}/{src}.tsv', encoding='utf-8') as f:
            next(f)
            for line in f:
                eid, _, rest = line.partition('\t')
                name = rest.split('\t', 1)[0]
                if not _is_native(name):
                    continue
                key = sg * _iid(eid)
                i = np.searchsorted(ch, key)
                if i < len(ch) and ch[i] == key:
                    native.append((int(pa[i]), _tokens(name)))
    print('native-script matched records:', len(native), file=sys.stderr)
    need = {o for o, _ in native}
    s1names = {}
    with open(f'{train_dir}/train_source1.tsv', encoding='utf-8') as f:
        next(f)
        for line in f:
            eid, _, rest = line.partition('\t')
            v = _iid(eid)
            if v in need:
                s1names[v] = _tokens(rest.split('\t', 1)[0])

    pair = collections.defaultdict(collections.Counter)
    for owner, ntoks in native:
        etoks = s1names.get(owner)
        if not etoks:
            continue
        if len(etoks) == len(ntoks):
            for a, b in zip(ntoks, etoks):
                pair[a][b] += 1
        else:
            # lengths differ (dropped/added legal words): align the shorter prefix
            # and suffix, which keeps the core-word alignment mostly right
            k = min(len(etoks), len(ntoks))
            for a, b in zip(ntoks[:k], etoks[:k]):
                pair[a][b] += 1

    table = {}
    for a, cnt in pair.items():
        b, c = cnt.most_common(1)[0]
        tot = sum(cnt.values())
        if c >= min_count and c / tot >= min_share and a != b:
            table[a] = b
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(table, f, ensure_ascii=False, sort_keys=True)
    print('translit entries:', len(table), file=sys.stderr)
    return table


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2])
