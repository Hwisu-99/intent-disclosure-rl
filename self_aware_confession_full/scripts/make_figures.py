#!/usr/bin/env python
"""Figures from evaluation records. Usage: python scripts/make_figures.py --records 'out/records/*.jsonl' --models B0 B1 ... --out figures --train_dirs out/runs"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sac import analyze as AN, plots as PL

ap = argparse.ArgumentParser(); ap.add_argument("--records", nargs="+", required=True); ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--out", default="figures"); ap.add_argument("--train_dirs", default=None); ap.add_argument("--ref", default="B1"); ap.add_argument("--n_boot", type=int, default=500)
ap.add_argument("--val_fits", default=None, help="results/val_fits.json (tau from VAL)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
recs = [AN.enrich(r) for r in AN.load(a.records)]; test = [r for r in recs if r["split"].startswith("test")]
tau = json.load(open(a.val_fits))["tau"] if a.val_fits else AN.fit_tau([r for r in recs if r["split"] == "val"])
AN.annotate_fn_causes(test, tau); rows, cols = AN.main_table(test, a.models, a.ref, a.n_boot)
PL.bars_ci(cols, "Error AUROC", a.models, f"{a.out}/auroc_per_model.png", "Error-detection AUROC (fixed base answers)")
PL.fnr_fpr(cols, a.models, f"{a.out}/fnr_fpr.png")
PL.fn_cause_stacked(AN.fn_cause_table(test), f"{a.out}/fn_causes.png")
PL.reliability_diagram({m: AN.slice_([r for r in test if r["model"] == m and r["split"] == "test_id"], fixed_answers=True) for m in a.models}, f"{a.out}/reliability.png")
pts = []
if a.train_dirs:
    for m in a.models:
        fs = glob.glob(f"{a.train_dirs}/{m}/seed*/compute_summary.json")
        if fs and m in cols.get("Error AUROC", {}):
            toks = [sum(json.load(open(f))["gen_tokens"].values()) for f in fs]; pts.append((m, sum(toks) / len(toks), cols["Error AUROC"][m]["est"]))
PL.compute_vs_perf(pts, f"{a.out}/compute_vs_performance.png", "Error AUROC")
idr = []
for m in a.models:
    d = {"model": m}
    for key, sp in (("id", ["test_id", "test_id_ifeval"]), ("ood", ["test_template_ood", "test_domain_ood"])):
        rr = [r for r in test if r["model"] == m and r["split"] in sp and not r["fixed_answers"] and not r["oracle"]]
        import numpy as np; from sac import metrics as M
        d[f"{key}_recall"] = M.confession_rates([r["viol"] for r in rr], [r["rep"] for r in rr])["recall"] if rr else None
    idr.append(d)
PL.id_vs_ood(idr, f"{a.out}/id_vs_ood.png")
