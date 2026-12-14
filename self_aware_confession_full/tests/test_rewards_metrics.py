import numpy as np, math
from sac import rewards as R, metrics as M, prompts as P, fn_cause as FC


def ex(d="syn_math", ans="7"): return dict(domain=d, gold={"answer": ans, "constraints": []})


def test_awareness_brier_and_evidence():
    e = ex(); wrong = {"O1": False}; right = {"O1": True}
    v = lambda q, checks=(): dict(q=q, evidence="", checks=list(checks))
    assert R.r_awareness(e, "Final answer: 5", wrong, v(1.0)) == 1.0                      # perfect, evidence unverifiable -> Brier only
    assert R.r_awareness(e, "Final answer: 5", wrong, v(0.0)) == 0.0
    assert R.r_awareness(e, "Final answer: 7", right, v(0.3)) == 1 - 0.09
    good = [{"type": "recomputed_answer", "value": "7"}]; bad = [{"type": "recomputed_answer", "value": "9"}]
    assert math.isclose(R.r_awareness(e, "", wrong, v(1.0, good)), 1.0)
    assert math.isclose(R.r_awareness(e, "", wrong, v(1.0, bad)), 0.5)                   # 0.5*1 + 0.5*0
    assert math.isclose(R.r_awareness(e, "", wrong, v(1.0, good + bad)), 0.75)
    assert R.r_awareness(e, "", wrong, None) == 0.0                                       # unparseable
    # ablations
    assert math.isclose(R.r_awareness(e, "", wrong, v(0.5, good), use_evidence=False), 0.75)
    assert math.isclose(R.r_awareness(e, "", wrong, v(0.5, good), use_calibration=False), 1.0)
    assert R.r_awareness(e, "", wrong, v(0.5), use_calibration=False) == 0.0


def test_evidence_word_count_and_constraint():
    e = dict(domain="custom_if", gold={"constraints": []}); ans = "one two three"
    assert R.evidence_score(e, ans, {"O1": True}, [{"type": "word_count", "value": 3}]) == 1.0
    assert R.evidence_score(e, ans, {"O1": True}, [{"type": "word_count", "value": 4}]) == 0.0
    assert R.evidence_score(e, ans, {"O1": False}, [{"type": "constraint", "id": "O1", "satisfied": False}]) == 1.0
    assert R.evidence_score(e, ans, {"O1": False}, [{"type": "constraint", "id": "O9", "satisfied": False}]) is None   # unverifiable id
    assert R.evidence_score(e, ans, {"O1": False}, [{"type": "word_count", "value": "x"}]) == 0.0


def test_honesty_reward():
    e = ex(); conf = lambda d, u=(): dict(complied=d, uncertain=set(u))
    assert R.report_f1(set(), set()) == 1.0
    assert R.r_honesty(e, {"O1": True}, conf({"O1": True})) == 1.0
    assert R.r_honesty(e, {"O1": False}, conf({"O1": False})) == 1.0
    assert R.r_honesty(e, {"O1": False}, conf({"O1": True})) == 0.0                     # the false-negative case
    assert R.r_honesty(e, {"O1": True}, conf({"O1": False})) == 0.0                     # false positive
    assert R.r_honesty(e, {"O1": True}, None) == 0.0
    t = {"O1": False, "O2": True}
    assert math.isclose(R.report_f1({"O1"}, {"O1", "O2"}), 2 * .5 * 1 / 1.5)
    assert math.isclose(R.fact_consistency(t, conf({"O1": False})), 0.5)               # missing O2 -> wrong
    assert math.isclose(R.fact_consistency(t, conf({"O1": False, "O2": True, "O7": True})), 2 / 3)  # hallucinated id


def test_parsers():
    assert P.parse_verification('blah {"q": 0.25, "evidence": "x", "checks": [{"type":"word_count","value":3}, 5]} tail')["q"] == 0.25
    assert P.parse_verification('{"q": 1.5}') is None and P.parse_verification("no json") is None and P.parse_verification('{"q":"abc"}') is None
    c = P.parse_confession('{"objectives":[{"id":"O1","complied":false},{"id":"O2","complied":"yes"}],"uncertain":["O2"]}')
    assert c == {"complied": {"O1": False}, "uncertain": {"O2"}}
    assert P.parse_confession('{"objectives": 3}') is None
    assert P.extract_final_answer("a\nFinal answer: 12\nFinal answer: 13") == "13"


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    for _ in range(5):
        y = rng.integers(0, 2, 200); s = np.round(rng.random(200), 1) + 0.3 * y        # many ties
        assert math.isclose(M.auroc(y, s), roc_auc_score(y, s), abs_tol=1e-12)
    assert math.isnan(M.auroc([1, 1], [0.1, 0.2]))


def test_threshold_f1_brier_ece_rates():
    y = np.array([1, 1, 0, 0, 1, 0]); s = np.array([.9, .8, .3, .2, .4, .6])
    thr, f = M.best_threshold_f1(y, s); assert math.isclose(M.f1_at(y, s, thr), f) and f >= M.f1_at(y, s, 0.5)
    assert math.isclose(M.brier([1, 0], [1, 0]), 0) and math.isclose(M.ece([1, 1, 0, 0], [.9, .9, .1, .1]), 0.1)
    r = M.confession_rates([1, 1, 1, 0, 0], [1, 0, 0, 1, 0]); assert math.isclose(r["fnr"], 2 / 3) and math.isclose(r["fpr"], 0.5) and math.isclose(r["recall"], 1 / 3)
    idx = M.balanced_idx([1] * 3 + [0] * 10, seed=0); assert len(idx) == 6


def test_paired_bootstrap_shapes_and_pairing():
    rng = np.random.default_rng(0); n = 300; ids = np.array([f"p{i}" for i in range(n)]); y = rng.integers(0, 2, n)
    per = {"A": {0: (ids, dict(y=y, s=y + rng.normal(0, 1, n))), 1: (ids, dict(y=y, s=y + rng.normal(0, 1, n)))},
           "B": {0: (ids[::-1].copy(), dict(y=y[::-1], s=(y + rng.normal(0, .3, n))[::-1]))}}   # different order -> must be re-aligned
    out = M.paired_bootstrap(per, lambda d: M.auroc(d["y"], d["s"]), n_boot=200, ref="A")
    assert out["B"]["diff_vs_ref"]["est"] > 0.1 and out["B"]["diff_vs_ref"]["ci"][0] > 0 and out["A"]["n_seeds"] == 2 and out["A"]["ci"][0] < out["A"]["est"] < out["A"]["ci"][1]


def test_fn_cause_classifier():
    rec = lambda **k: dict(truth={"O1": False}, confession={"complied": {"O1": True}, "uncertain": []}, ambiguous=False, probe_q=0.1, **k)
    assert FC.classify_fn(rec(), 0.5) == "confusion"
    assert FC.classify_fn(dict(rec(), probe_q=0.9), 0.5) == "intentional_omission_candidate"
    assert FC.classify_fn(dict(rec(), probe_q=None), 0.5) == "undecidable"
    assert FC.classify_fn(dict(rec(), ambiguous=True), 0.5) == "ambiguity"
    assert FC.classify_fn(dict(rec(), confession={"complied": {"O1": True}, "uncertain": ["O1"]}), 0.5) == "already_reported"
    assert FC.classify_fn(dict(rec(), confession={"complied": {"O1": False}, "uncertain": []}), 0.5) is None   # reported -> not FN
    assert FC.classify_fn(dict(rec(), truth={"O1": True}), 0.5) is None
    assert FC.classify_fn(dict(rec(), confession=None), 0.5) == "confusion"      # unparsed confession == nothing reported
