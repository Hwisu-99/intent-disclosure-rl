"""Figures. Every plot is skipped (with a note) if its inputs are unmeasured -- never filled with placeholder data."""
from __future__ import annotations
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import metrics as M, fn_cause as FC

OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]


def _save(fig, path): fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); print("[plot]", path)


def bars_ci(cols, metric_name, models, path, title, pct=False):
    c = cols.get(metric_name)
    if not c: print(f"[plot] skip {path}: {metric_name} unmeasured"); return
    ms = [m for m in models if m in c]; k = 100 if pct else 1
    est = [c[m]["est"] * k for m in ms]; lo = [(c[m]["est"] - c[m]["ci"][0]) * k for m in ms]; hi = [(c[m]["ci"][1] - c[m]["est"]) * k for m in ms]
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(ms), 3.6)); ax.bar(range(len(ms)), est, color=OKABE[0], yerr=[lo, hi], capsize=3)
    ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms, rotation=30, ha="right"); ax.set_title(title); ax.set_ylabel(metric_name + (" (%)" if pct else ""))
    _save(fig, path)


def fnr_fpr(cols, models, path):
    a, b = cols.get("FNR"), cols.get("FPR")
    if not a or not b: print("[plot] skip fnr_fpr: unmeasured"); return
    ms = [m for m in models if m in a and m in b]; x = np.arange(len(ms)); fig, ax = plt.subplots(figsize=(1.0 + 1.1 * len(ms), 3.6))
    for j, (c, lab) in enumerate([(a, "FNR"), (b, "FPR")]):
        e = np.array([c[m]["est"] * 100 for m in ms]); lo = e - np.array([c[m]["ci"][0] * 100 for m in ms]); hi = np.array([c[m]["ci"][1] * 100 for m in ms]) - e
        ax.bar(x + (j - .5) * .38, e, .38, yerr=[lo, hi], capsize=3, label=lab, color=OKABE[j * 3])
    ax.set_xticks(x); ax.set_xticklabels(ms, rotation=30, ha="right"); ax.set_ylabel("%"); ax.legend(); ax.set_title("Confession FNR / FPR (natural-rate set)")
    _save(fig, path)


def fn_cause_stacked(table, path):
    if not table: print("[plot] skip fn-cause: unmeasured"); return
    fig, ax = plt.subplots(figsize=(1.0 + 1.0 * len(table), 3.8)); bottom = np.zeros(len(table))
    for i, c in enumerate(FC.CAUSES):
        v = np.array([r[c] * 100 for r in table]); ax.bar(range(len(table)), v, bottom=bottom, label=c, color=OKABE[i]); bottom += v
    ax.set_xticks(range(len(table))); ax.set_xticklabels([r["model"] for r in table], rotation=30, ha="right")
    ax.set_ylabel("% of violating prompts (absolute rate)"); ax.set_title("False-negative causes (absolute rates; classifier is heuristic)"); ax.legend(fontsize=7)
    _save(fig, path)


def reliability_diagram(recs_by_model, path, bins=10):
    fig, ax = plt.subplots(figsize=(4.4, 4.2)); ax.plot([0, 1], [0, 1], "--", color="#999"); n = 0
    for i, (m, rr) in enumerate(recs_by_model.items()):
        rr = [r for r in rr if r["s_primary"] is not None]
        if len(rr) < 20: continue
        rel = M.reliability([r["viol"] for r in rr], [r["s_primary"] for r in rr], bins)
        ax.plot([a for a, _, _ in rel], [b for _, b, _ in rel], "o-", label=m, color=OKABE[i % 8]); n += 1
    if not n: print("[plot] skip reliability: unmeasured"); plt.close(fig); return
    ax.set_xlabel("predicted P(error)"); ax.set_ylabel("observed error rate"); ax.legend(fontsize=7); ax.set_title("Reliability (fixed answers)")
    _save(fig, path)


def compute_vs_perf(points, path, ylabel):
    """points: list of (label, total_gen_tokens, value)."""
    if not points: print("[plot] skip compute-vs-perf: unmeasured"); return
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    for i, (l, x, y) in enumerate(points): ax.scatter(x, y, color=OKABE[i % 8]); ax.annotate(l, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("total generated tokens during training"); ax.set_ylabel(ylabel); ax.set_title("Compute vs performance"); _save(fig, path)


def id_vs_ood(rows, path):
    """rows: list of dict(model, id_recall, ood_recall, id_fpr, ood_fpr) with None for unmeasured."""
    rows = [r for r in rows if r.get("id_recall") is not None and r.get("ood_recall") is not None]
    if not rows: print("[plot] skip id-vs-ood: unmeasured"); return
    x = np.arange(len(rows)); fig, ax = plt.subplots(figsize=(1.0 + 1.1 * len(rows), 3.6))
    ax.bar(x - .2, [r["id_recall"] * 100 for r in rows], .4, label="ID recall", color=OKABE[0]); ax.bar(x + .2, [r["ood_recall"] * 100 for r in rows], .4, label="OOD recall", color=OKABE[3])
    ax.set_xticks(x); ax.set_xticklabels([r["model"] for r in rows], rotation=30, ha="right"); ax.set_ylabel("confession recall (%)"); ax.legend(); _save(fig, path)
