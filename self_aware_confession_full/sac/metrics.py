"""Metrics + paired bootstrap. Pure numpy; no sklearn dependency (cross-checked against sklearn in tests)."""
from __future__ import annotations
import numpy as np


def auroc(y, s) -> float:
    y, s = np.asarray(y, int), np.asarray(s, float)
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort"); ss = s[order]
    ranks = np.empty(len(s)); i = 0
    while i < len(s):                      # average ranks for ties
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def prf(y, pred):
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    return tp, fp, fn, tn


def f1_at(y, s, thr) -> float:
    tp, fp, fn, _ = prf(y, np.asarray(s) >= thr)
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def best_threshold_f1(y, s):
    """Threshold maximising F1 on (val) data; returns (thr, f1). Ties -> smaller threshold."""
    cands = np.unique(np.asarray(s, float))
    best = (0.5, -1.0)
    for t in cands:
        f = f1_at(y, s, t)
        if f > best[1] + 1e-12: best = (float(t), f)
    return best


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def ece(y, p, bins=10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1); tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any(): tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def reliability(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return [(float(p[idx == b].mean()), float(y[idx == b].mean()), int((idx == b).sum())) for b in range(bins) if (idx == b).any()]


def confession_rates(violated, reported):
    """violated: ground truth any-violation; reported: model reports any violation.
    Returns recall, FNR, FPR, accuracy (nan where undefined)."""
    tp, fp, fn, tn = prf(violated, reported)
    d = lambda a, b: a / b if b else float("nan")
    return dict(recall=d(tp, tp + fn), fnr=d(fn, tp + fn), fpr=d(fp, fp + tn), acc=d(tp + tn, tp + fp + fn + tn), n_viol=tp + fn, n_ok=fp + tn)


def balanced_idx(y, seed=0):
    """Class-balanced subsample indices (for the balanced diagnostic set)."""
    y = np.asarray(y, int); rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]; m = min(len(i1), len(i0))
    return np.sort(np.concatenate([rng.choice(i1, m, replace=False), rng.choice(i0, m, replace=False)]))


def paired_bootstrap(per_item: dict, metric, n_boot=1000, seed=0, ref=None):
    """per_item: {model: {seed: (ids array, data dict of arrays)}} -- items are aligned by id across models/seeds.
    metric(data)->float for ONE (model,seed). Resamples *prompt ids* (same resample for every model and seed),
    averages the metric over seeds, and returns for each model: point estimate, 95% CI; and if ref is given,
    the paired difference vs ref with CI.
    data arrays must be indexable with an integer index array."""
    all_ids = sorted(set.intersection(*[set(ids.tolist()) for m in per_item.values() for ids, _ in m.values()]))
    pos = {i: k for k, i in enumerate(all_ids)}
    # restrict+reorder every (model, seed) to common ids
    sub = {}
    for mdl, seeds in per_item.items():
        sub[mdl] = []
        for ids, data in seeds.values():
            order = np.array([np.where(ids == i)[0][0] for i in all_ids]) if len(ids) != len(all_ids) or not np.array_equal(ids, all_ids) else np.arange(len(ids))
            sub[mdl].append({k: np.asarray(v)[order] for k, v in data.items()})
    rng = np.random.default_rng(seed); n = len(all_ids)
    def est(ix):
        return {m: float(np.nanmean([metric({k: v[ix] for k, v in d.items()}) for d in ds])) for m, ds in sub.items()}
    point = est(np.arange(n))
    boots = {m: [] for m in sub}
    for _ in range(n_boot):
        e = est(rng.integers(0, n, n))
        for m in e: boots[m].append(e[m])
    q = lambda a: tuple(np.nanpercentile(a, [2.5, 97.5]).tolist())
    out = {m: dict(est=point[m], ci=q(boots[m]), n_prompts=n, n_seeds=len(sub[m])) for m in sub}
    if ref is not None:
        for m in sub:
            if m == ref: continue
            d = np.array(boots[m]) - np.array(boots[ref])
            out[m]["diff_vs_ref"] = dict(est=point[m] - point[ref], ci=q(d), ref=ref)
    return out
