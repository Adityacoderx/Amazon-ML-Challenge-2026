"""EXPERIMENT - graph / collective stacker. Evaluated during development, NOT used for the final submission
(public LB 0.972976 vs 0.979038 for the simple blend in make_final.py; see Documentation section 5.3).

Every candidate (record q -> Source-1 entity e) is compared with the OTHER records that e attracted
(S2<->S3 char-TF-IDF similarity); a two-stage LightGBM stacker is trained on these collective features
plus the LightGBM and cross-encoder scores, and its threshold is tuned on exact macro F0.5 with
test-like entity density. It scored best out-of-fold but transferred worst to the leaderboard, because
the entity-level out-of-fold sample shows each entity ~4x fewer false-positive sources than the test set.

    python3 src/experiments/graph_stacker.py stack --work boost --out output_stacker
    python3 src/experiments/graph_stacker.py write --work boost --out output_stacker --variant s2 --force-thr 0.8
"""
import gc
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from er_boost import (argmax_pairs, bucket, build_parser, finish_args, group_starts,  # noqa: E402
                      load_split, log, within_group, write_lists)


def get_args(argv=None):
    ap = build_parser()
    ap._actions[1].choices = ['stack', 'write']  # positional 'cmd'
    ap.add_argument('--out', default='output_stacker', help='submission folder')
    ap.add_argument('--no-ce', action='store_true', help='stack without cross-encoder features')
    ap.add_argument('--no-cands', action='store_true', help='do not write candidate_pairs.tsv')
    ap.add_argument('--draws', type=int, default=2, help='random anchor draws averaged on test')
    ap.add_argument('--anchor-thr', type=float, default=0.5)
    ap.add_argument('--max-anchors', type=int, default=8)
    ap.add_argument('--test-distractor', type=float, default=0.40, help='distractor share assumed for test')
    ap.add_argument('--lgb-lr', type=float, default=0.08)
    ap.add_argument('--lgb-leaves', type=int, default=63)
    ap.add_argument('--lgb-rounds', type=int, default=1500)
    ap.add_argument('--variant', default='auto', choices=['auto', 'lgb', 's1', 's2'])
    ap.add_argument('--force-thr', type=float, default=0.0)
    ap.add_argument('--lb-lgb', type=float, default=0.971101,
                    help='public LB of LightGBM-only at threshold 0.85, used for a rough LB estimate')
    a = finish_args(ap.parse_args(argv))
    if a.smoke:
        a.draws = 1
    return a


# =============================================================================== graph features
def tfidf_rows(texts, n_jobs):
    import scipy.sparse as sp
    from joblib import Parallel, delayed
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.preprocessing import normalize
    hv = HashingVectorizer(analyzer='char_wb', ngram_range=(3, 3), n_features=2 ** 20,
                           alternate_sign=False, norm=None, lowercase=False, dtype=np.float32)
    texts = [t[:80] for t in texts]
    k = max(1, min(len(texts) // 20000, n_jobs * 8))
    if k == 1:
        mats = [hv.transform(texts)]
    else:
        chunks = [texts[j * len(texts) // k:(j + 1) * len(texts) // k] for j in range(k)]
        mats = Parallel(n_jobs=n_jobs)(delayed(hv.transform)(c) for c in chunks)
    X = sp.vstack(mats).tocsr()
    X.data = np.log1p(X.data)
    df = np.bincount(X.indices, minlength=X.shape[1])
    idf = (np.log((1 + X.shape[0]) / (1 + df)) + 1).astype(np.float32)
    X.data *= idf[X.indices]
    return normalize(X, copy=False)


def rowdot(X, i, j, chunk=1_000_000):
    out = np.empty(len(i), np.float32)
    for s in range(0, len(i), chunk):
        out[s:s + chunk] = np.asarray(X[i[s:s + chunk]].multiply(X[j[s:s + chunk]]).sum(axis=1)).ravel()
    return out


def stack32(cols):
    out = np.empty((len(cols[0]), len(cols)), np.float32)
    for j, c in enumerate(cols):
        out[:, j] = c
    return out


def seg_max(v, rep, st, n, fill):
    out = np.full(n, fill, np.float32)
    if len(rep):
        out[rep[st]] = np.maximum.reduceat(v, st)
    return out


G_NAMES = ['n', 'ent_n', 'self_anchor', 'max_sc', 'max_sn', 'max_sa', 'mean_sc', 'p_at_max', 'wp',
           'maxp', 'gap', 'n_hi', 'n_lo', 'maxp_hi', 'maxp_lo', 'n_above', 'sum_p']


def graph_feats(ql, el, bp, Xn, Xa, qempty, anchor_ok, thr, max_anc):
    """Collective features for pairs (record ql -> entity el) given base probabilities bp.
    Anchors of entity e = records whose arg-max is e with bp >= thr (top max_anc by bp)."""
    n = len(ql)
    am = argmax_pairs(ql, bp)
    anc_pool = am[(bp[am] >= thr) & anchor_ok[ql[am]]]
    anc_pool = anc_pool[np.lexsort((-bp[anc_pool], el[anc_pool]))]
    if len(anc_pool):
        ae = el[anc_pool]
        st = group_starts(ae)
        rk = np.arange(len(anc_pool)) - np.repeat(st, np.diff(np.r_[st, len(anc_pool)]))
        anc_pool = anc_pool[rk < max_anc]
    ae = el[anc_pool]
    ue, ust, ucnt = np.unique(ae, return_index=True, return_counts=True)
    if len(ue):
        pos = np.minimum(np.searchsorted(ue, el), len(ue) - 1)
        has = ue[pos] == el
        c = np.where(has, ucnt[pos], 0)
        s = np.where(has, ust[pos], 0)
    else:
        c = np.zeros(n, np.int64)
        s = np.zeros(n, np.int64)
    rep = np.repeat(np.arange(n), c)
    off = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
    anc = anc_pool[np.repeat(s, c) + off]
    keep = ql[anc] != ql[rep]
    rep, anc = rep[keep], anc[keep]
    qa, qb = ql[rep], ql[anc]
    sn = rowdot(Xn, qa, qb)
    sa = rowdot(Xa, qa, qb)
    sc = np.where(qempty[qa] | qempty[qb], sn, 0.5 * (sn + sa)).astype(np.float32)
    ap = bp[anc].astype(np.float32)
    st = group_starts(rep)
    cnt = np.bincount(rep, minlength=n).astype(np.float32)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean_sc = np.bincount(rep, weights=sc, minlength=n) / cnt
        wp = np.bincount(rep, weights=ap * sc, minlength=n) / np.bincount(rep, weights=sc, minlength=n)
    p_at_max = np.full(n, np.nan, np.float32)
    if len(rep):
        o2 = np.lexsort((-sc, rep))
        f2 = np.r_[True, rep[o2][1:] != rep[o2][:-1]]
        p_at_max[rep[o2][f2]] = ap[o2][f2]
    maxp = seg_max(ap, rep, st, n, 0.0)
    hi, lo_ = sc >= 0.5, sc < 0.25
    F = stack32([
        cnt, c, c - cnt,
        seg_max(sc, rep, st, n, -1.0), seg_max(sn, rep, st, n, -1.0), seg_max(sa, rep, st, n, -1.0),
        mean_sc, p_at_max, wp, maxp, bp - maxp,
        np.bincount(rep, weights=hi, minlength=n), np.bincount(rep, weights=lo_, minlength=n),
        seg_max(np.where(hi, ap, 0).astype(np.float32), rep, st, n, 0.0),
        seg_max(np.where(lo_, ap, 0).astype(np.float32), rep, st, n, 0.0),
        np.bincount(rep, weights=ap > bp[rep], minlength=n),
        np.bincount(rep, weights=ap, minlength=n),
    ])
    return F


# =============================================================================== stacker
def base_feats(P, T, ce):
    pql, pel = P['pql'], P['pel']
    cols = [P['lgb_p'], P['lgb_rank'], P['lgb_margin'], P['lgb_ncand'], P['lgb_nge']]
    names = ['lgb_p', 'lgb_rank', 'lgb_margin', 'lgb_ncand', 'lgb_nge']
    if ce is not None:
        r, m, sz, _ = within_group(P['pq'], np.nan_to_num(ce, nan=-20.0), absent=-20.0)
        cols += [ce, r, m, sz, 1 / (1 + np.exp(-np.nan_to_num(ce, nan=-20.0))) - P['lgb_p']]
        names += ['ce', 'ce_rank', 'ce_margin', 'n_scored', 'ce_minus_lgb']
    q_empty = np.array([not x for x in T['q_addr']], np.float32)
    e_empty = np.array([not x for x in T['e_addr']], np.float32)
    q_len = np.array([len(x) for x in T['q_name']], np.float32)
    e_len = np.array([len(x) for x in T['e_name']], np.float32)
    cols += [q_empty[pql], e_empty[pel], T['q_nonascii'][pql], T['q_src'][pql].astype(np.float32),
             q_len[pql], e_len[pel]]
    names += ['q_empty', 'e_empty', 'q_nonascii', 'q_src', 'q_len', 'e_len']
    return stack32(cols), names


def lgb_params(a):
    return dict(objective='binary', learning_rate=a.lgb_lr, num_leaves=a.lgb_leaves, min_data_in_leaf=100,
                feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                verbose=-1, num_threads=os.cpu_count() or 4, seed=0)


def fit_cv(a, X, y, f2, names, tag):
    import lightgbm as lgb
    oof = np.zeros(len(y), np.float32)
    models = []
    for k in (0, 1):
        tr, va = f2 == k, f2 != k
        dtr = lgb.Dataset(X[tr], y[tr], feature_name=names, free_raw_data=True)
        dva = lgb.Dataset(X[va], y[va], reference=dtr)
        m = lgb.train(lgb_params(a), dtr, a.lgb_rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        oof[va] = m.predict(X[va], num_iteration=m.best_iteration)
        models.append(m)
        log(f'  {tag} fold {k}: best_iter {m.best_iteration}, valid logloss {m.best_score["valid_0"]["binary_logloss"]:.5f}')
    imp = sum(m.feature_importance('gain') for m in models)
    top = np.argsort(-imp)[:12]
    log(f'  {tag} top features: ' + ', '.join(f'{names[i]}' for i in top))
    return oof, models


def predict_models(models, X):
    return np.mean([m.predict(X, num_iteration=m.best_iteration) for m in models], axis=0).astype(np.float32)


def predict_blocks(models, blocks, chunk=3_000_000):
    n = len(blocks[0])
    out = np.empty(n, np.float32)
    for s in range(0, n, chunk):
        out[s:s + chunk] = predict_models(models, np.hstack([b[s:s + chunk] for b in blocks]))
    return out


def make_eval_ctx(P, rec_mask, w_d, n_perm=6):
    """Macro-F0.5 evaluation context.  The OOF sample holds only a fraction r of each entity's
    records, which makes per-entity F0.5 over-penalise misses and under-penalise false merges
    (threshold ends up too low).  Fix: pool ~1/r random entities into one pseudo-entity, which
    restores test-like record density; singletons are pooled among themselves."""
    n_s1 = len(P['singleton'])
    r = float(P['r'])
    rng = np.random.default_rng(123)
    ents_ns = np.flatnonzero(~P['singleton'])
    ents_s = np.flatnonzero(P['singleton'])
    gids = []
    for _ in range(n_perm):
        g_ns = np.floor(rng.permutation(len(ents_ns)) * r).astype(np.int64)
        g_s = np.floor(rng.permutation(len(ents_s)) * r).astype(np.int64) + (g_ns.max() + 1 if len(g_ns) else 0)
        gids.append(np.r_[g_ns, g_s])
    tt = P['e_true'][rec_mask]
    ntrue = np.bincount(tt[tt >= 0], minlength=n_s1)
    return dict(e_true=P['e_true'], rec_mask=rec_mask, n_s1=n_s1, w_d=w_d, ents=np.r_[ents_ns, ents_s],
                gids=gids, ntrue=ntrue, ent_eval=(ntrue > 0) | P['singleton'])


def _pooled_f(tp, fn, fp, C):
    ents = C['ents']
    out = []
    for g in C['gids']:
        G = g.max() + 1
        a_ = np.bincount(g, weights=tp[ents], minlength=G)
        b_ = np.bincount(g, weights=fn[ents], minlength=G)
        c_ = np.bincount(g, weights=fp[ents], minlength=G)
        den = 1.25 * a_ + 0.25 * b_ + c_
        out.append(np.where(den > 0, 1.25 * a_ / np.maximum(den, 1e-9), 1.0).mean())
    return float(np.mean(out))


def tune(tag, pq, pe, p, C, fixed=None, quiet=False):
    am = argmax_pairs(pq, p)
    be, bpv, t = pe[am], p[am], C['e_true'][pq[am]]
    m0 = C['rec_mask'][pq[am]]
    be, bpv, t = be[m0], bpv[m0], t[m0]
    n_s1, ntrue = C['n_s1'], C['ntrue']
    grid = [fixed] if fixed else list(np.round(np.arange(0.30, 0.995, 0.005), 3))
    res = []
    for thr in grid:
        a_ = np.where(bpv >= thr, be, -1)
        ok = a_ >= 0
        tp = np.bincount(a_[ok & (a_ == t)], minlength=n_s1).astype(np.float64)
        wrong = ok & (a_ != t)
        fpd = np.bincount(a_[wrong & (t < 0)], minlength=n_s1)
        fpo = np.bincount(a_[wrong & (t >= 0)], minlength=n_s1)
        fn = ntrue - tp
        f_pool = _pooled_f(tp, fn, fpo + C['w_d'] * fpd, C)
        den = 1.25 * tp + 0.25 * fn + fpo + C['w_d'] * fpd
        f_raw = np.where(den > 0, 1.25 * tp / np.maximum(den, 1e-9), 1.0)[C['ent_eval']].mean()
        prec = tp.sum() / max(ok.sum(), 1)
        rec = tp.sum() / max(ntrue.sum(), 1)
        res.append((thr, f_pool, f_raw, prec, rec))
    best = max(res, key=lambda r: r[1])
    if not quiet:
        log(f'  {tag:7s} thr={best[0]:.3f}  macroF0.5 test-like={best[1]:.5f}  (per-entity OOF {best[2]:.5f})  '
            f'P={best[3]:.4f} R={best[4]:.4f}')
    return best



def load_ce(a, split):
    fs = [f'{a.work}/ce_{split}_f{k}.npy' for k in (0, 1)]
    have = [f for f in fs if os.path.exists(f)]
    if not have:
        return None
    arrs = [np.load(f) for f in have]
    if split == 'oof':
        if len(have) < 2:
            return None
        out = arrs[0].copy()
        m = np.isnan(out)
        out[m] = arrs[1][m]
        return out
    if len(have) < 2:
        log(f'WARNING: only {have} available for test cross-encoder scores')
    with np.errstate(all='ignore'):
        return np.nanmean(np.stack(arrs), axis=0).astype(np.float32)


def cmd_stack(a):
    ce_o = None if a.no_ce else load_ce(a, 'oof')
    use_ce = ce_o is not None and load_ce(a, 'test') is not None
    if not a.no_ce and not use_ce:
        log('WARNING: cross-encoder scores not found - stacking without them')
        ce_o = None
    nj = os.cpu_count() or 4
    Po, To = load_split(a, 'oof')
    y = Po['y'].astype(np.int8)
    f2 = Po['fold'][Po['pq']]
    if use_ce and np.isnan(ce_o).any():
        log(f'WARNING: {np.isnan(ce_o).sum():,} OOF pairs without cross-encoder score')
    rec_mask = Po['has']
    share_d = float(Po['share_d'])
    t_ = a.test_distractor
    w_d = (t_ / (1 - t_)) / max(share_d / (1 - share_d), 1e-6)
    C = make_eval_ctx(Po, rec_mask, w_d)
    log(f'stack: OOF pairs {len(y):,} | eval entities {C["ent_eval"].sum():,} | pool size ~{1 / float(Po["r"]):.2f} | '
        f'OOF distractor share {share_d:.3f} -> FP weight for distractors {w_d:.2f} (test share {t_})')

    Xb_o, names_b = base_feats(Po, To, ce_o)
    qempty_o = np.array([not x for x in To['q_addr']])
    log('stack: char TF-IDF for OOF records')
    Xn_o = tfidf_rows(To['q_name'], nj)
    Xa_o = tfidf_rows(To['q_addr'], nj)
    ok_o = np.ones(len(To['uq']), bool)
    gnames = lambda pre: [f'{pre}_{g}' for g in G_NAMES]  # noqa: E731

    # ---- stage 1
    G1_o = graph_feats(Po['pql'], Po['pel'], Po['lgb_p'], Xn_o, Xa_o, qempty_o, ok_o, a.anchor_thr, a.max_anchors)
    X1_o = np.hstack([Xb_o, G1_o])
    n1 = names_b + gnames('g1')
    log(f'stack: stage-1 features {X1_o.shape}')
    p1_o, M1 = fit_cv(a, X1_o, y, f2, n1, 'stage1')
    del X1_o
    # ---- stage 2
    G2_o = graph_feats(Po['pql'], Po['pel'], p1_o, Xn_o, Xa_o, qempty_o, ok_o, a.anchor_thr, a.max_anchors)
    r1, m1, _, _ = within_group(Po['pq'], p1_o)
    X2_o = np.hstack([Xb_o, G1_o, G2_o, stack32([p1_o, r1, m1])])
    n2 = n1 + gnames('g2') + ['p1', 'p1_rank', 'p1_margin']
    p2_o, M2 = fit_cv(a, X2_o, y, f2, n2, 'stage2')
    del X2_o, G1_o, G2_o
    gc.collect()

    log('stack: OOF macro F0.5 (all OOF entities, exact metric, test-like density + distractor weight)')
    args_t = (Po['pq'], Po['pe'])
    res = {'lgb': tune('lgb', *args_t, Po['lgb_p'], C)}
    ref = tune('lgb@.85', *args_t, Po['lgb_p'], C, fixed=0.85)
    if use_ce:
        tune('ce', *args_t, (1 / (1 + np.exp(-ce_o))).astype(np.float32), C)
    res['s1'] = tune('s1', *args_t, p1_o, C)
    res['s2'] = tune('s2', *args_t, p2_o, C)
    var = max(res, key=lambda k: res[k][1]) if a.variant == 'auto' else a.variant
    thr = a.force_thr or res[var][0]
    p_var = {'lgb': Po['lgb_p'], 's1': p1_o, 's2': p2_o}[var]
    f_var = tune(var, *args_t, p_var, C, fixed=thr, quiet=True)[1]
    log(f'stack: CHOSEN variant={var} thr={thr:.3f} | OOF gain vs LightGBM@0.85: {f_var - ref[1]:+.5f} '
        f'-> rough (usually optimistic) LB estimate {a.lb_lgb + f_var - ref[1]:.4f} (LightGBM@0.85 LB = {a.lb_lgb})')
    del Po, To, Xn_o, Xa_o, Xb_o
    gc.collect()

    # ---- test
    Pt, Tt = load_split(a, 'test')
    ce_t = load_ce(a, 'test') if use_ce else None
    Xb_t, _ = base_feats(Pt, Tt, ce_t)
    qempty_t = np.array([not x for x in Tt['q_addr']])
    log('stack: char TF-IDF for test records')
    Xn_t = tfidf_rows(Tt['q_name'], nj)
    Xa_t = tfidf_rows(Tt['q_addr'], nj)
    uq_t = Tt['uq']
    del Tt
    gc.collect()
    r_s = float(np.load(f'{a.work}/prep_oof.npz')['r'])
    p1_t = np.zeros(len(Pt['pq']), np.float32)
    p2_t = np.zeros(len(Pt['pq']), np.float32)
    if var != 'lgb':
        for d in range(a.draws):
            ok_t = (bucket(uq_t, 1000 + d, 1_000_000) < int(r_s * 1_000_000))
            G1 = graph_feats(Pt['pql'], Pt['pel'], Pt['lgb_p'], Xn_t, Xa_t, qempty_t, ok_t, a.anchor_thr, a.max_anchors)
            p1d = predict_blocks(M1, [Xb_t, G1])
            p1_t += p1d / a.draws
            if True:  # stage 2 is always scored so both variants are saved
                G2 = graph_feats(Pt['pql'], Pt['pel'], p1d, Xn_t, Xa_t, qempty_t, ok_t, a.anchor_thr, a.max_anchors)
                r1, m1, _, _ = within_group(Pt['pq'], p1d)
                p2_t += predict_blocks(M2, [Xb_t, G1, G2, stack32([p1d, r1, m1])]) / a.draws
                del G2
            del G1
            gc.collect()
            log(f'  test draw {d + 1}/{a.draws} done (anchor rate {r_s:.3f})')
    p_final = {'lgb': Pt['lgb_p'], 's1': p1_t, 's2': p2_t}[var]

    # ---- write submission
    os.makedirs(a.out, exist_ok=True)
    paths = pickle.load(open(f'{a.work}/paths.pkl', 'rb'))
    Z = np.load(paths['test'], allow_pickle=True)
    s1_ids, q_ids = Z['s1_ids'], Z['q_ids']
    am = argmax_pairs(Pt['pq'], p_final)
    am = am[p_final[am] >= thr]
    ms, mq = Pt['pe'][am], Pt['pq'][am]
    n_rec = len(np.unique(Z['q_idx'])) if not a.smoke else len(np.unique(Pt['pq']))
    log(f'test: {len(mq):,} matches | {len(np.unique(ms)):,}/{len(s1_ids):,} S1 entities matched | '
        f'{len(mq) / max(n_rec, 1):.3f} of records assigned')
    write_lists(f'{a.out}/matching_results.tsv', 'source1_entity_id\tmatched_entity_ids', s1_ids, ms, q_ids, mq)
    log(f'wrote {a.out}/matching_results.tsv')
    if not a.no_cands:
        qa_, sa_ = Z['q_idx'].astype(np.int64), Z['s1_idx'].astype(np.int64)
        if a.smoke:
            k = bucket(qa_, 99, 1000) < int(a.smoke_frac * 1000)
            qa_, sa_ = qa_[k], sa_[k]
        write_lists(f'{a.out}/candidate_pairs.tsv', 'source1_entity_id\tcandidate_entity_ids', s1_ids, sa_, q_ids, qa_)
        log(f'wrote {a.out}/candidate_pairs.tsv')
    if var != 'lgb':
        alts = [(var, thr - 0.05), (var, thr + 0.05)] + [(v, res[v][0]) for v in ('s1', 's2') if v != var]
        for v, t in alts:
            pv = {'s1': p1_t, 's2': p2_t}[v]
            am2 = argmax_pairs(Pt['pq'], pv)
            am2 = am2[pv[am2] >= t]
            d = f'{a.out}/alt_{v}_thr{t:.3f}'
            os.makedirs(d, exist_ok=True)
            write_lists(f'{d}/matching_results.tsv', 'source1_entity_id\tmatched_entity_ids', s1_ids,
                        Pt['pe'][am2], q_ids, Pt['pq'][am2])
            log(f'wrote alternative {d}/matching_results.tsv ({len(am2):,} matches)')
    np.savez(f'{a.out}/boost_test_scores.npz', q_idx=Pt['pq'], s1_idx=Pt['pe'], p_lgb=Pt['lgb_p'],
             p_s1=p1_t, p_s2=p2_t, ce=ce_t if ce_t is not None else np.zeros(0), variant=var, thr=thr)
    log('done')


def cmd_write(a):
    """Re-write the submission from saved scores with another --variant / --force-thr (seconds)."""
    S = np.load(f'{a.out}/boost_test_scores.npz', allow_pickle=True)
    var = str(S['variant']) if a.variant == 'auto' else a.variant
    thr = a.force_thr or float(S['thr'])
    p = {'lgb': S['p_lgb'], 's1': S['p_s1'], 's2': S['p_s2']}[var]
    paths = pickle.load(open(f'{a.work}/paths.pkl', 'rb'))
    Z = np.load(paths['test'], allow_pickle=True)
    am = argmax_pairs(S['q_idx'], p)
    am = am[p[am] >= thr]
    write_lists(f'{a.out}/matching_results.tsv', 'source1_entity_id\tmatched_entity_ids', Z['s1_ids'],
                S['s1_idx'][am], Z['q_ids'], S['q_idx'][am])
    log(f'wrote {a.out}/matching_results.tsv with variant={var} thr={thr:.3f}: {len(am):,} matches')


def main(argv=None):
    a = get_args(sys.argv[1:] if argv is None else list(argv))
    if a.cmd == 'stack':
        cmd_stack(a)
    else:
        cmd_write(a)


if __name__ == '__main__':
    main()
