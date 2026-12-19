#!/usr/bin/env python3
"""Stage 2 - cross-encoder re-scoring of the best LightGBM candidates (GPU; we used Kaggle, 2 x T4).

Input : the stage-1 artefacts (work/oof_artifacts.npz, work/test_artifacts.npz) and the raw TSVs.
Output: --work folder with
    prep_{oof,test}.npz / text_{oof,test}.pkl   pairs to re-score (top-k per record, LightGBM p >= lo),
                                                folds, labels and cleaned texts
    ce_model_{0,1}/                             the two fine-tuned cross-encoders
    ce_oof_f{0,1}.npy, ce_test_f{0,1}.npy       their logits (out-of-fold on train, all test pairs)

Cross-encoder: a multilingual transformer (default intfloat/multilingual-e5-small, MIT licence) reads
"<entity name> | <entity address>" and "<record name> | <record address>" as one sentence pair and
outputs one logit. It is trained twice, 2-fold by Source-1 entity: model k trains on fold k and scores
fold 1-k, so every training pair gets an honest out-of-fold score; test pairs get the mean of both.
With two GPUs the folds run in parallel (one process per GPU).

    python3 src/er_boost.py prep --data dataset --oof work/oof_artifacts.npz --test work/test_artifacts.npz --work boost
    python3 src/er_boost.py ce   --data dataset --oof work/oof_artifacts.npz --test work/test_artifacts.npz --work boost
    python3 src/er_boost.py all  ...        # prep + ce
    python3 src/er_boost.py all --smoke     # quick end-to-end check on ~2% of the records

Every step is resumable: finished outputs in --work are skipped unless --force is given.
The final decision (blend + threshold) is made by make_final.py. An experimental graph stacker that
also uses these outputs lives in experiments/graph_stacker.py (not used for the final submission).
Only the provided training data and an openly licensed pretrained model are used.
"""
import argparse
import contextlib
import gc
import glob
import os
import pickle
import re
import subprocess
import sys
import time

import numpy as np

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


# =============================================================================== utilities
def find(name, roots):
    for r in roots:
        if not r or not os.path.exists(r):
            continue
        if os.path.isfile(os.path.join(r, name)):
            return os.path.join(r, name)
        hits = sorted((h for h in glob.glob(os.path.join(r, '**', name), recursive=True)
                       if '__MACOSX' not in h), key=len)
        if hits:
            return hits[0]
    raise FileNotFoundError(f'{name} not found under {roots}; pass --data / --oof / --test')


def hbits(x, salt):
    x = np.asarray(x, np.int64).astype(np.uint64)
    with np.errstate(over='ignore'):
        h = (x + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h


def bucket(x, salt, mod):
    return (hbits(x, salt) % np.uint64(mod)).astype(np.int64)


def group_starts(keys_sorted):
    if len(keys_sorted) == 0:
        return np.zeros(0, np.int64)
    return np.r_[0, np.flatnonzero(keys_sorted[1:] != keys_sorted[:-1]) + 1]


def within_group(q, p, absent=0.0, ge=None):
    """Per element: rank of p inside its group q (0 = best), margin (p - best other),
    group size and (optionally) number of group members with p >= ge."""
    n = len(q)
    rank = np.zeros(n, np.int32)
    margin = np.zeros(n, np.float32)
    size_u = np.zeros(n, np.int32)
    nge = np.zeros(n, np.int32)
    if n == 0:
        return rank, margin, size_u, nge
    o = np.lexsort((-p, q))
    qs, ps = q[o], p[o].astype(np.float32)
    st = group_starts(qs)
    size = np.diff(np.r_[st, n])
    gs = np.repeat(st, size)
    rk = np.arange(n) - gs
    best = ps[gs]
    sec = np.repeat(np.where(size > 1, ps[np.minimum(st + 1, n - 1)], absent).astype(np.float32), size)
    rank[o] = rk
    margin[o] = np.where(rk == 0, ps - sec, ps - best)
    size_u[o] = np.repeat(size, size)
    if ge is not None:
        nge[o] = np.repeat(np.add.reduceat((ps >= ge).astype(np.int32), st), size)
    return rank, margin, size_u, nge


def argmax_pairs(q, p):
    o = np.lexsort((-p, q))
    first = np.r_[True, q[o][1:] != q[o][:-1]] if len(q) else np.zeros(0, bool)
    return o[first]


_WS = re.compile(r'\s+')
_NULLS = {'null', 'none', 'nan', 'n/a', 'na', '-', '--', 'nil'}
try:
    from anyascii import anyascii as _anyascii
except Exception:  # pragma: no cover
    import unicodedata

    def _anyascii(s):
        return unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    print('WARNING: anyascii not installed (pip install anyascii) - using a weaker fallback', flush=True)


def clean(s):
    if not s:
        return ''
    if not s.isascii():
        s = _anyascii(s)
    s = _WS.sub(' ', s).strip().lower()
    return '' if s in _NULLS else s


def nonascii_frac(s):
    if not s or s.isascii():
        return 0.0
    return sum(ord(c) > 127 for c in s) / len(s)


def read_needed(paths, ids):
    """Read (name, address) for the given ids from TSVs (entity_id, name, address, country)."""
    pos = dict(zip(ids, range(len(ids))))
    names = [''] * len(ids)
    addrs = [''] * len(ids)
    found = 0
    for path in paths:
        with open(path, encoding='utf-8', errors='replace') as f:
            next(f)
            for line in f:
                parts = line.rstrip('\r\n').split('\t')
                j = pos.get(parts[0])
                if j is None:
                    continue
                names[j] = parts[1] if len(parts) > 1 else ''
                addrs[j] = parts[2] if len(parts) > 2 else ''
                found += 1
    log(f'  text found for {found}/{len(ids)} ids ({", ".join(os.path.basename(p) for p in paths)})')
    if found < 0.99 * len(ids):
        log('  WARNING: many ids without text - check that artifacts and TSVs are from the same run/data')
    return names, addrs



# =============================================================================== args
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['prep', 'ce', 'ce-fold', 'all'])
    ap.add_argument('--fold', type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument('--data', default=None, help='folder with the TSVs (searched recursively; default /kaggle/input)')
    ap.add_argument('--oof', default=None, help='oof_artifacts.npz (default: searched under /kaggle/input)')
    ap.add_argument('--test', default=None, help='test_artifacts.npz (default: searched under /kaggle/input)')
    ap.add_argument('--work', default=None, help='work folder (default boost/, or boost_smoke/ with --smoke)')
    ap.add_argument('--smoke', action='store_true', help='quick end-to-end run on ~2%% of records')
    ap.add_argument('--smoke-frac', type=float, default=0.02)
    ap.add_argument('--force', action='store_true', help='re-run steps even if their outputs exist')
    # pair selection
    ap.add_argument('--topk', type=int, default=4, help='re-score the top-k LightGBM candidates of each record')
    ap.add_argument('--lo', type=float, default=0.003, help='... that have LightGBM p >= lo')
    ap.add_argument('--max-test-pairs', type=int, default=14_000_000,
                    help='raise --lo automatically until the test pairs to re-score fit this budget')
    # cross-encoder
    ap.add_argument('--model', default='intfloat/multilingual-e5-small')
    ap.add_argument('--max-train', type=int, default=2_000_000, help='training pairs per cross-encoder')
    ap.add_argument('--epochs', type=float, default=2.0)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--lr', type=float, default=6e-5)
    ap.add_argument('--max-len', type=int, default=128)
    ap.add_argument('--score-bs', type=int, default=1024)
    ap.add_argument('--workers', type=int, default=2, help='tokenizer worker processes')
    return ap


def finish_args(a):
    if a.smoke:
        a.work = a.work or 'boost_smoke'
        a.max_train = min(a.max_train, 20_000)
    a.work = a.work or 'boost'
    return a


def get_args(argv=None):
    return finish_args(build_parser().parse_args(argv))


# =============================================================================== prep
def prep_split(a, split, npz_path, s1_paths, q_paths, gt_path=None):
    log(f'[{split}] loading {npz_path}')
    Z = np.load(npz_path, allow_pickle=True)
    q = Z['q_idx'].astype(np.int64)
    e = Z['s1_idx'].astype(np.int64)
    p = Z['p'].astype(np.float32)
    y = Z['y'].astype(np.int8) if (split == 'oof' and 'y' in Z.files) else None
    s1_ids, q_ids = Z['s1_ids'], Z['q_ids']
    n_q, n_s1 = len(q_ids), len(s1_ids)
    if a.smoke:
        keep = bucket(q, 99, 1000) < int(a.smoke_frac * 1000)
        q, e, p = q[keep], e[keep], p[keep]
        y = y[keep] if y is not None else None
    log(f'[{split}] {len(q):,} candidate pairs, {len(np.unique(q)):,} records, {n_s1:,} S1 entities')
    rank, margin, ncand, nge = within_group(q, p, absent=0.0, ge=0.1)
    sc = (rank < a.topk) & (p >= a.lo)
    out = dict(pq=q[sc], pe=e[sc], lgb_p=p[sc], lgb_rank=rank[sc], lgb_margin=margin[sc],
               lgb_ncand=ncand[sc], lgb_nge=nge[sc], n_q=n_q, n_s1=n_s1)
    log(f'[{split}] pairs to re-score (top-{a.topk}, p>={a.lo}): {sc.sum():,} '
        f'({sc.sum() / max(len(np.unique(q)), 1):.2f} per record)')
    if split == 'test':
        log(f'[test] rough cross-encoder scoring time per GPU: ~{sc.sum() / (4000 * 60):.0f} min')

    if split == 'oof':
        s1pos = dict(zip(s1_ids.tolist(), range(n_s1)))
        present = np.unique(q)
        qpos = dict(zip(q_ids[present].tolist(), present.tolist()))
        e_true = np.full(n_q, -1, np.int64)
        singleton = np.zeros(n_s1, bool)
        n_gt_rec = 0
        with open(gt_path, encoding='utf-8') as f:
            next(f)
            for line in f:
                s, _, rest = line.rstrip('\r\n').partition('\t')
                si = s1pos.get(s)
                if si is None:
                    continue
                ids = [x for x in rest.split(',') if x]
                if not ids:
                    singleton[si] = True
                    continue
                n_gt_rec += len(ids)
                for x in ids:
                    g = qpos.get(x)
                    if g is not None:
                        e_true[g] = si
        if y is None:
            log('[oof] no y in artifacts - labels rebuilt from ground truth')
            y = (e_true[q] == e).astype(np.int8)
        out['y'] = y[sc]
        pos_pairs = y == 1
        agree = (e_true[q[pos_pairs]] == e[pos_pairs]).mean() if pos_pairs.any() else float('nan')
        log(f'[oof] ground truth vs artifact labels agreement: {agree:.4f} (should be ~1.0)')
        top = rank == 0
        amax = np.full(n_q, -1, np.int64)
        amax[q[top]] = e[top]
        has = amax >= 0
        key = np.where(e_true >= 0, e_true, amax)
        fold = np.full(n_q, -1, np.int8)
        fold[has] = bucket(key[has], 1, 2)
        matched = has & (e_true >= 0)
        share_d = 1.0 - matched.sum() / max(has.sum(), 1)
        hit_all = np.zeros(n_q, bool)
        hit_all[q[pos_pairs]] = True
        hit_sc = np.zeros(n_q, bool)
        hit_sc[q[pos_pairs & sc]] = True
        r = matched.sum() / max(n_gt_rec, 1)
        log(f'[oof] records with candidates {has.sum():,} | distractor share {share_d:.3f} | '
            f'blocking recall {hit_all[matched].mean():.4f} | after top-{a.topk}/lo filter {hit_sc[matched].mean():.4f}')
        log(f'[oof] OOF sample covers {r:.3f} of all ground-truth records (anchor sub-sampling rate for test)')
        out.update(e_true=e_true, fold=fold, has=has, singleton=singleton,
                   fold_e=bucket(np.arange(n_s1), 1, 2).astype(np.int8), share_d=share_d, r=r)

    # texts
    uq = np.unique(out['pq'])
    ue = np.unique(out['pe'])
    qn, qa = read_needed(q_paths, q_ids[uq].tolist())
    en, ea = read_needed(s1_paths, s1_ids[ue].tolist())
    T = dict(uq=uq, ue=ue,
             q_name=np.array([clean(x) for x in qn], object),
             q_addr=np.array([clean(x) for x in qa], object),
             q_nonascii=np.array([nonascii_frac(x) for x in qn], np.float32),
             q_src=np.array([1 if str(x).startswith('S3') else 0 for x in q_ids[uq].tolist()], np.int8),
             e_name=np.array([clean(x) for x in en], object),
             e_addr=np.array([clean(x) for x in ea], object))
    out['pql'] = np.searchsorted(uq, out['pq'])
    out['pel'] = np.searchsorted(ue, out['pe'])
    np.savez(f'{a.work}/prep_{split}.npz', **out)
    with open(f'{a.work}/text_{split}.pkl', 'wb') as f:
        pickle.dump(T, f, protocol=4)
    log(f'[{split}] saved prep')
    del Z
    gc.collect()


def cmd_prep(a):
    if not a.force and all(os.path.exists(f'{a.work}/{x}') for x in
                           ('prep_oof.npz', 'prep_test.npz', 'text_oof.pkl', 'text_test.pkl')):
        log('prep: already done')
        return
    os.makedirs(a.work, exist_ok=True)
    roots = [a.data, '/kaggle/input', '.']
    F = {k: find(f'{k}.tsv', roots) for k in
         ['train_source1', 'train_source2', 'train_source3', 'train_ground_truth',
          'test_source1', 'test_source2', 'test_source3']}
    oof = a.oof or find('oof_artifacts.npz', ['/kaggle/input', '.'])
    test = a.test or find('test_artifacts.npz', ['/kaggle/input', '.'])
    for k, v in list(F.items()) + [('oof', oof), ('test', test)]:
        log(f'  {k:20s} {v}')
    Z = np.load(test, allow_pickle=True)
    q, p = Z['q_idx'].astype(np.int64), Z['p'].astype(np.float32)
    if a.smoke:
        keep = bucket(q, 99, 1000) < int(a.smoke_frac * 1000)
        q, p = q[keep], p[keep]
    rank = within_group(q, p)[0]
    for lo in sorted({a.lo, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3}):
        if lo < a.lo:
            continue
        n = int(((rank < a.topk) & (p >= lo)).sum())
        if n <= a.max_test_pairs:
            break
    if lo != a.lo:
        log(f'  --lo raised {a.lo} -> {lo} so that test pairs ({n:,}) fit --max-test-pairs')
    a.lo = lo
    del Z, q, p, rank
    gc.collect()
    prep_split(a, 'oof', oof, [F['train_source1']], [F['train_source2'], F['train_source3']],
               F['train_ground_truth'])
    prep_split(a, 'test', test, [F['test_source1']], [F['test_source2'], F['test_source3']])
    with open(f'{a.work}/paths.pkl', 'wb') as f:
        pickle.dump(dict(oof=oof, test=test), f)


def load_split(a, split):
    P = dict(np.load(f'{a.work}/prep_{split}.npz', allow_pickle=True))
    with open(f'{a.work}/text_{split}.pkl', 'rb') as f:
        T = pickle.load(f)
    return P, T


def pair_texts(P, T, sel):
    e_txt = np.array([n + ' | ' + ad for n, ad in zip(T['e_name'], T['e_addr'])], object)
    q_txt = np.array([n + ' | ' + ad for n, ad in zip(T['q_name'], T['q_addr'])], object)
    return e_txt[P['pel'][sel]], q_txt[P['pql'][sel]]


# =============================================================================== cross-encoder
def _torch():
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch, dev


class _BatchDS:
    def __init__(self, batches):
        self.b = batches

    def __len__(self):
        return len(self.b)

    def __getitem__(self, i):
        return self.b[i]


class _Collate:
    def __init__(self, tok, A, B, max_len):
        self.tok, self.A, self.B, self.L = tok, A, B, max_len

    def __call__(self, items):
        idx = items[0]
        enc = self.tok(self.A[idx].tolist(), self.B[idx].tolist(), truncation=True,
                       max_length=self.L, padding=True, return_tensors='pt')
        return idx, dict(enc)


def _loader(tok, A, B, batches, a):
    torch, _ = _torch()
    return torch.utils.data.DataLoader(_BatchDS(batches), batch_size=1, shuffle=False,
                                       collate_fn=_Collate(tok, A, B, a.max_len),
                                       num_workers=a.workers, persistent_workers=False)


def _amp(dev):
    torch, _ = _torch()
    return torch.autocast('cuda', dtype=torch.float16) if dev == 'cuda' else contextlib.nullcontext()


def ce_predict(model, tok, A, B, a):
    torch, dev = _torch()
    n = len(A)
    out = np.zeros(n, np.float32)
    if n == 0:
        return out
    ln = np.fromiter((len(x) + len(y) for x, y in zip(A, B)), np.int32, n)
    order = np.argsort(ln, kind='stable')
    batches = [order[i:i + a.score_bs] for i in range(0, n, a.score_bs)]
    model.eval()
    t = time.time()
    with torch.no_grad():
        for k, (idx, enc) in enumerate(_loader(tok, A, B, batches, a)):
            enc = {kk: v.to(dev, non_blocking=True) for kk, v in enc.items()}
            with _amp(dev):
                lo = model(**enc, return_dict=False)[0]
            out[idx] = lo.float().view(-1).cpu().numpy()
            if k % 500 == 0 and k:
                done = (k + 1) * a.score_bs
                log(f'    scored {done:,}/{n:,}  ({done / (time.time() - t):.0f} pairs/s)')
    return out


def _load_model(path, torch, dev, num_labels=1):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=num_labels,
                                                               ignore_mismatched_sizes=True)
    return tok, model.to(dev)


def ce_train(a, P, T, sel, mdir, tag):
    torch, dev = _torch()
    torch.manual_seed(a.fold)
    rng = np.random.default_rng(a.fold)
    pl, yl = P['lgb_p'][sel], P['y'][sel]
    sel = sel[(pl < 0.99) | (yl == 0) | (rng.random(len(sel)) < 0.3)]  # focus on hard pairs
    tr = sel if len(sel) <= a.max_train else rng.choice(sel, a.max_train, replace=False)
    A, B = pair_texts(P, T, tr)
    y = P['y'][tr].astype(np.float32)
    log(f'{tag} train: {len(tr):,} pairs ({y.mean():.3f} positive) | {a.model} | {dev}'
        f'{" " + torch.cuda.get_device_name(0) if dev == "cuda" else ""}')
    tok, model = _load_model(a.model, torch, dev)
    n_steps = int(np.ceil(len(tr) * a.epochs / a.bs))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (n_steps - s) / max(1, n_steps - warm)))
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
    except Exception:  # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=dev == 'cuda')
    lossf = torch.nn.BCEWithLogitsLoss()
    model.train()
    step, t = 0, time.time()
    while step < n_steps:
        perm = rng.permutation(len(tr))
        batches = [perm[i:i + a.bs] for i in range(0, len(perm), a.bs)]
        for idx, enc in _loader(tok, A, B, batches, a):
            enc = {kk: v.to(dev, non_blocking=True) for kk, v in enc.items()}
            yb = torch.from_numpy(y[idx]).to(dev)
            with _amp(dev):
                lo = model(**enc, return_dict=False)[0].view(-1)
            loss = lossf(lo.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 500 == 0 or step == 50:
                el = time.time() - t
                log(f'{tag}   step {step}/{n_steps} loss {loss.item():.4f}  eta {el / step * (n_steps - step) / 60:.1f} min')
            if step >= n_steps:
                break
    os.makedirs(mdir, exist_ok=True)
    model.save_pretrained(mdir)
    tok.save_pretrained(mdir)
    log(f'{tag} saved {mdir}')
    return tok, model


def ce_score_split(a, model, tok, P, T, sel, dst, tag):
    A, B = pair_texts(P, T, sel)
    log(f'{tag} scoring {len(sel):,} pairs -> {os.path.basename(dst)}')
    CH = 1_000_000
    parts = []
    base = dst[:-4]
    for ci, st in enumerate(range(0, len(sel), CH)):
        cp = f'{base}_chunk{ci:04d}.npy'
        if os.path.exists(cp) and not a.force:
            parts.append(np.load(cp))
            continue
        s = ce_predict(model, tok, A[st:st + CH], B[st:st + CH], a)
        np.save(cp, s)
        parts.append(s)
        log(f'{tag}   {min(st + CH, len(sel)):,}/{len(sel):,}')
    full = np.full(len(P['pq']), np.nan, np.float32)
    if len(sel):
        full[sel] = np.concatenate(parts)
    np.save(dst, full)
    for cp in glob.glob(f'{base}_chunk*.npy'):
        os.remove(cp)
    return full


def cmd_ce_fold(a):
    """Cross-encoder k: trained on OOF fold k, scores OOF fold 1-k (out-of-fold) and all test pairs."""
    k = a.fold
    tag = f'[ce{k}]'
    torch, dev = _torch()
    mdir = f'{a.work}/ce_model_{k}'
    P, T = load_split(a, 'oof')
    fold_pair = P['fold'][P['pq']]
    if a.force or not os.path.exists(f'{mdir}/config.json'):
        tok, model = ce_train(a, P, T, np.flatnonzero(fold_pair == k), mdir, tag)
    else:
        tok, model = _load_model(mdir, torch, dev)
    dst = f'{a.work}/ce_oof_f{k}.npy'
    if a.force or not os.path.exists(dst):
        s = ce_score_split(a, model, tok, P, T, np.flatnonzero(fold_pair == 1 - k), dst, tag)
        m = ~np.isnan(s)
        yv = P['y'][m]
        if 0 < yv.mean() < 1:
            from sklearn.metrics import roc_auc_score
            log(f'{tag} out-of-fold AUC on re-scored pairs: cross-encoder {roc_auc_score(yv, s[m]):.5f} | '
                f'LightGBM {roc_auc_score(yv, P["lgb_p"][m]):.5f} | '
                f'avg {roc_auc_score(yv, 0.5 * P["lgb_p"][m] + 0.5 / (1 + np.exp(-s[m]))):.5f}')
    del P, T
    gc.collect()
    dst = f'{a.work}/ce_test_f{k}.npy'
    if a.force or not os.path.exists(dst):
        P, T = load_split(a, 'test')
        ce_score_split(a, model, tok, P, T, np.arange(len(P['pq'])), dst, tag)
    log(f'{tag} done')
    del model
    if dev == 'cuda':
        torch.cuda.empty_cache()


def cmd_ce(a, passthrough):
    todo = [k for k in (0, 1) if a.force or not all(
        os.path.exists(f'{a.work}/ce_{s}_f{k}.npy') for s in ('oof', 'test'))]
    if not todo:
        log('ce: already done')
        return
    import torch
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    log(f'ce: folds {todo} | GPUs visible: {ngpu}')
    if (ngpu >= 2 or os.environ.get('ERB_FORCE_PARALLEL')) and len(todo) == 2:
        procs = []
        for k in todo:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k))
            cmd = [sys.executable, '-u', os.path.abspath(__file__), 'ce-fold', '--fold', str(k)] + passthrough
            procs.append(subprocess.Popen(cmd, env=env))
        rc = [pr.wait() for pr in procs]
        if any(rc):
            raise SystemExit(f'ce: a fold process failed (exit codes {rc}) - see the log above')
    else:
        for k in todo:
            a.fold = k
            cmd_ce_fold(a)
    log('ce: finished')



# =============================================================================== output
def write_lists(path, header, s1_ids, si, q_ids, qi):
    order = np.argsort(si, kind='stable')
    s_sorted, q_sorted = si[order], qi[order]
    bounds = np.searchsorted(s_sorted, np.arange(len(s1_ids) + 1))
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(header + '\n')
        for i, sid in enumerate(s1_ids.tolist()):
            lo_, hi_ = bounds[i], bounds[i + 1]
            if hi_ > lo_:
                ids = q_ids[q_sorted[lo_:hi_]].tolist()
                f.write(sid + '\t' + ','.join(dict.fromkeys(ids)) + '\n')
            else:
                f.write(sid + '\t\n')


def main(argv=None):
    raw = sys.argv[1:] if argv is None else list(argv)
    a = get_args(raw)
    os.makedirs(a.work, exist_ok=True)
    if a.cmd in ('prep', 'all'):
        cmd_prep(a)
    if a.cmd in ('ce', 'all'):
        cmd_ce(a, raw[1:])
    if a.cmd == 'ce-fold':
        cmd_ce_fold(a)


if __name__ == '__main__':
    main()
