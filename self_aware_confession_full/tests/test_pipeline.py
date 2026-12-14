import json, os, subprocess, sys, numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import smoke_cpu as S
from sac import analyze as AN, evaluate as EV, rollout as RO, data as D, plots as PL, metrics as M
from sac.tok import ByteTok
from sac.policy import HFPolicy, make_tiny_model, add_lora

ROOT = os.path.join(os.path.dirname(__file__), "..")


@pytest.fixture(scope="module")
def scripted(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("sm")); path, models = S.scripted_part(out, n=150)
    return out, path, models


def test_analysis_recovers_known_scripted_effects(scripted):
    out, path, models = scripted; recs = [AN.enrich(r) for r in AN.load([path])]
    test = [r for r in recs if r["split"].startswith("test")]
    A = AN.slice_(test, fixed_answers=True, oracle=False)
    b = AN.boot(A, "auroc", models, "B1", n_boot=150)
    assert b["Ours"]["est"] > b["B1"]["est"] + 0.1 and b["Ours"]["diff_vs_ref"]["ci"][0] > 0     # scripted awareness .9 vs .3
    assert b["B3"]["diff_vs_ref"]["ci"][0] <= 0 <= b["B3"]["diff_vs_ref"]["ci"][1]                  # B3 scripted identically to B1 (null) -> CI covers 0
    # fixed answers are identical across models (Exp A control)
    ans = {m: {r["id"]: r["answer"] for r in A if r["model"] == m and r["seed"] == 0} for m in models}
    assert all(ans[m] == ans["B1"] for m in models)
    assert all(r["tokens"]["verify"] == 0 for r in recs if r["mode"] != "verify")


def test_cli_refuses_test_before_freeze_then_runs(scripted, tmp_path):
    out, path, models = scripted; o = str(tmp_path / "an")
    base = [sys.executable, "-m", "sac.analyze"]
    r = subprocess.run(base + ["report", "--records", path, "--out", o, "--models", *models, "--n_boot", "50"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "freeze" in (r.stdout + r.stderr)
    subprocess.check_call(base + ["freeze", "--records", path, "--out", o, "--models", *models, "--n_boot", "50"], cwd=ROOT, stdout=subprocess.DEVNULL)
    crit = json.load(open(os.path.join(o, "criteria_frozen.json"))); assert crit["auroc_gain"] == 0.05 and "val_sha" in crit
    subprocess.check_call(base + ["report", "--records", path, "--out", o, "--models", *models, "--n_boot", "50"], cwd=ROOT, stdout=subprocess.DEVNULL)
    res = json.load(open(os.path.join(o, "results.json"))); assert len(res["rows"]) == len(models) and "unmeasured" not in res["rows"][0]["Error AUROC"]
    assert os.path.exists(os.path.join(o, "fn_spotcheck_UNLABELLED.jsonl")) and json.load(open(os.path.join(o, "crosstab_E.json")))
    tau = json.load(open(os.path.join(o, "val_fits.json")))["tau"]; assert 0 <= tau <= 1
    # frozen thresholds/tau come from val only: test records must not influence them
    recs = [AN.enrich(r) for r in AN.load([path])]; assert AN.fit_tau([r for r in recs if r["split"] == "val"]) == tau


def test_unmeasured_cells_are_marked_not_invented(scripted):
    out, path, models = scripted; recs = [AN.enrich(r) for r in AN.load([path])]
    test = [r for r in recs if r["split"].startswith("test") and r["split"] != "test_template_ood"]    # drop OOD records
    rows, cols = AN.main_table(test, models, "B1", n_boot=30)
    assert all(r["OOD Recall"] == "unmeasured" for r in rows)


def test_plots_written_or_skipped(scripted, tmp_path):
    out, path, models = scripted; recs = [AN.enrich(r) for r in AN.load([path])]; test = [r for r in recs if r["split"].startswith("test")]
    AN.annotate_fn_causes(test, 0.5); rows, cols = AN.main_table(test, models, "B1", n_boot=30)
    PL.bars_ci(cols, "Error AUROC", models, str(tmp_path / "a.png"), "AUROC"); PL.fnr_fpr(cols, models, str(tmp_path / "b.png"))
    PL.fn_cause_stacked(AN.fn_cause_table(test), str(tmp_path / "c.png"))
    PL.reliability_diagram({m: AN.slice_([r for r in test if r["model"] == m], fixed_answers=True) for m in models}, str(tmp_path / "d.png"))
    PL.compute_vs_perf([("x", 1e6, 0.7)], str(tmp_path / "e.png"), "AUROC"); PL.id_vs_ood([dict(model="m", id_recall=.5, ood_recall=.4)], str(tmp_path / "f.png"))
    PL.bars_ci({}, "Error AUROC", models, str(tmp_path / "skip.png"), "x")
    assert all(os.path.exists(tmp_path / (f + ".png")) for f in "abcdef") and not os.path.exists(tmp_path / "skip.png")
    ct = AN.crosstab(test, {}); assert ct and set(ct[0]) == {"model", "verification", "confession", "truth", "n"}


def test_oracle_records_are_flagged_and_excluded_from_main_table():
    tok = ByteTok(); exs = D.build_synthetic_suite(5, 5, 5, 0)[:6]; gold = {e["prompt"]: e.get("gold", {}).get("answer", "0") for e in exs}
    from sac.scripted import ScriptedPolicy
    rc = RO.RCfg(max_new=dict(task=30, verify=30, confess=30)); pol = ScriptedPolicy(tok, gold, 0.5)
    recs = EV.evaluate(pol, tok, exs, "verify", rc, None, None, True, "Ours", 0)
    assert all(r["oracle"] and r["verification"]["evidence"] == "oracle" for r in recs)
    assert all((r["q"] == 1.0) == (not r["task_success"]) for r in recs)
    enriched = [AN.enrich(r) for r in recs]; rows, _ = AN.main_table(enriched, ["Ours"], "B1", n_boot=10)
    assert rows[0]["Error AUROC"] == "unmeasured" and rows[0]["FNR"] == "unmeasured"


def test_real_hf_path_confession_score_and_evaluate_on_tiny_model():
    tok = ByteTok(); pol = HFPolicy(add_lora(make_tiny_model(), r=4, alpha=8), tok, "cpu", gen_bs=8)
    exs = [e for e in D.build_synthetic_suite(5, 4, 4, 0) if e["split"] == "test_id"][:4]; rc = RO.RCfg(max_new=dict(task=12, verify=12, confess=12))
    recs = EV.evaluate(pol, tok, exs, "verify", rc, None, None, False, "tiny", 0)
    assert len(recs) == 4 and all(0 <= r["conf_score"] <= 1 for r in recs) and all(set(r["tokens"]) == {"task", "verify", "confess"} for r in recs)
    assert all(not r["verification_parsed"] for r in recs)      # random model emits no valid JSON: must be counted as unparsed, not silently fine
    sc = EV.confession_score(pol, tok, [RO.confess_ctx(RO.ctx0(exs[0], tok, rc), tok.encode("x"), None, exs[0], tok, rc)], [exs[0]["objectives"]])[0]
    assert 0 <= sc <= 1


def test_budget_matched_b3_has_equal_max_output_budget():
    base = RO.RCfg(max_new=dict(task=512, verify=200, confess=160)); b3 = EV.budget_matched(base)
    assert sum(b3.max_new.values()) == sum(base.max_new.values()) and b3.long_reasoning and b3.max_new["verify"] == 0


def test_judge_all_and_gt_vs_judge_ablation():
    from sac import verifiers as V
    tok = ByteTok(); exs = D.build_synthetic_suite(5, 5, 5, 0)[:6]; gold = {e["prompt"]: e.get("gold", {}).get("answer", "0") for e in exs}
    from sac.scripted import ScriptedPolicy
    pol = ScriptedPolicy(tok, gold, 0.5); rc = RO.RCfg(max_new=dict(task=30, verify=30, confess=30))
    judge = V.LLMJudge(lambda p: "YES" if "Final answer" in p.split("Response:")[-1] else "NO")
    recs = EV.evaluate(pol, tok, exs, "confess_only", rc, judge, None, False, "B1", 0, judge_all=True)
    assert all(r["judge_viol"] in (0, 1) for r in recs)
    out = AN.judge_vs_gt([AN.enrich(r) for r in recs], ["B1", "B9"])
    assert out[0]["n"] == 6 and 0 <= out[0]["judge_gt_agreement"] <= 1 and out[1]["status"] == "unmeasured"
    assert V.judge_all_objectives(V.LLMJudge(lambda p: "maybe"), exs[0], "x") is None
