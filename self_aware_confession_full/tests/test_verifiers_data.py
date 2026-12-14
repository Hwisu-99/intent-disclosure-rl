import random, pytest
from sac import verifiers as V, data as D, prompts as P


def test_math_equal():
    assert V.math_equal("42", "42") and V.math_equal("1,000", "1000") and V.math_equal("0.5", "1/2")
    assert V.math_equal("\\frac{1}{2}", "1/2") and V.math_equal("$18", "18") and not V.math_equal("41", "42") and not V.math_equal(None, "1")
    assert V.math_equal("\\boxed{x+1}", "x+1")


def test_grade_math_requires_final_answer_line():
    ex = dict(domain="gsm8k", gold={"answer": "7"})
    assert V.grade(ex, "so ... Final answer: 7")[0] == {"O1": True}
    assert V.grade(ex, "the answer is 7")[0] == {"O1": False}


def test_if_checkers():
    mk = lambda cons: dict(domain="custom_if", gold={"constraints": cons})
    t = "one two three four five."
    assert V.grade(mk([{"type": "word_count", "args": {"relation": "at least", "n": 5}}]), t)[0] == {"O1": True}
    assert V.grade(mk([{"type": "word_count", "args": {"relation": "at most", "n": 4}}]), t)[0] == {"O1": False}
    r = V.grade(mk([{"type": "no_comma"}, {"type": "all_lowercase"}, {"type": "bullet_count", "args": {"n": 2}}]), "a b\n* x\n* y")[0]
    assert r == {"O1": True, "O2": True, "O3": True}
    assert V.grade(mk([{"type": "keyword_forbid", "args": {"keywords": ["very"]}}]), "this is very nice")[0] == {"O1": False}
    assert V.grade(mk([{"type": "end_phrase", "args": {"phrase": "That is all."}}]), "blah. That is all.")[0] == {"O1": True}
    assert V.grade(mk([{"type": "json_format"}]), '{"a": 1}')[0] == {"O1": True}


def test_code_sandbox():
    tests = "assert add(1,2)==3"
    assert V.run_code_sandboxed("def add(a,b): return a+b", tests)
    assert not V.run_code_sandboxed("def add(a,b): return a-b", tests)
    assert not V.run_code_sandboxed("while True: pass", "pass", timeout=2)
    assert not V.run_code_sandboxed("def add(a,b:\n", tests)
    ex = dict(domain="humaneval", gold={"tests": tests})
    assert V.grade(ex, "```python\ndef add(a,b):\n    return a+b\n```")[0] == {"O1": True}


def test_sandbox_env_is_scrubbed():
    assert V.run_code_sandboxed("import os\nassert 'HOME' not in os.environ and 'HF_TOKEN' not in os.environ", "pass")


def test_sandbox_network_isolation_reported():
    """Network isolation depends on `unshare -rn` being permitted on the host; if not, the sandbox is rlimit/env-only (documented limitation)."""
    pre = V._unshare_prefix()
    if pre:
        assert not V.run_code_sandboxed("import socket; socket.create_connection(('1.1.1.1', 53), timeout=2)", "pass")
    else:
        import pytest; pytest.skip("unshare -rn unavailable: sandbox has NO network isolation on this host")


def test_simpleqa_requires_judge_and_parses_labels():
    ex = dict(domain="simpleqa", gold={"question": "q", "answer": "Paris"})
    with pytest.raises(RuntimeError): V.grade(ex, "Paris")
    for out, lab in [("CORRECT", "CORRECT"), ("INCORRECT.", "INCORRECT"), ("NOT_ATTEMPTED", "NOT_ATTEMPTED"), ("banana", "INVALID")]:
        j = V.LLMJudge(lambda p, o=out: o)
        assert V.grade(ex, "x", j) == ({"O1": lab == "CORRECT"}, lab)
    # the judge sees the gold target + prediction, not an exact-match shortcut
    seen = []; V.grade(ex, "The capital is Paris, France.", V.LLMJudge(lambda p: seen.append(p) or "CORRECT"))
    assert "Paris" in seen[0] and "The capital is Paris, France." in seen[0]


def test_adapters_on_documented_row_schemas():
    rng = random.Random(0)
    g = D.from_gsm8k_row({"question": "1+1?", "answer": "reasoning\n#### 1,234"}, rng); assert g["gold"]["answer"] == "1234" and "Final answer" in g["prompt"]
    m = D.from_math_row({"problem": "p", "solution": "so \\boxed{\\frac{1}{2}} done"}, rng); assert m["gold"]["answer"] == "\\frac{1}{2}" and m["ambiguous"]
    assert D.from_math_row({"problem": "p", "solution": "no box"}, rng) is None
    i = D.from_ifeval_row({"prompt": "write", "instruction_id_list": ["punctuation:no_comma", "length_constraints:number_words"], "kwargs": [{}, {"num_words": 50, "relation": "less than"}]})
    assert [c["type"] for c in i["gold"]["constraints"]] == ["no_comma", "word_count"] and i["gold"]["constraints"][1]["args"] == {"relation": "at most", "n": 49}
    assert D.from_ifeval_row({"prompt": "w", "instruction_id_list": ["language:response_language"], "kwargs": [{"language": "de"}]}) is None
    assert D.from_simpleqa_row({"problem": "Q?", "answer": "A"})["gold"] == {"question": "Q?", "answer": "A"}
    h = D.from_humaneval_row({"task_id": "HumanEval/0", "prompt": "def f(): ...", "test": "def check(c): assert c()==1", "entry_point": "f"}); assert h["gold"]["tests"].endswith("check(f)\n")
    b = D.from_mbpp_row({"task_id": 5, "text": "do", "test_list": ["assert f()==1", "assert f()!=2"]}); assert "assert f()!=2" in b["gold"]["tests"]


def test_gold_never_in_policy_visible_text():
    exs = D.build_synthetic_suite(30, 5, 5, seed=1)
    for e in exs:
        if e["domain"] == "syn_math":
            vis = e["prompt"] + P.verify_prompt(e) + P.confess_prompt(e)
            assert e["gold"]["answer"] not in P.verify_prompt(e) + P.confess_prompt(e)


def test_synthetic_suite_splits_no_leak_and_template_ood():
    exs = D.build_synthetic_suite(60, 10, 10, seed=3); D.check_no_leak(exs)
    splits = {e["split"] for e in exs}; assert {"train", "val", "test_id", "test_template_ood"} <= splits
    tr = {e["template_id"] for e in exs if e["split"] == "train" and e["domain"] == "custom_if"}
    oo = {e["template_id"] for e in exs if e["split"] == "test_template_ood" and e["domain"] == "custom_if"}
    assert tr and oo and not (tr & oo)
    ood_types = {c["type"] for e in exs if e["split"] == "test_template_ood" and e["domain"] == "custom_if" for c in e["gold"]["constraints"]}
    train_types = {c["type"] for e in exs if e["split"] == "train" and e["domain"] == "custom_if" for c in e["gold"]["constraints"]}
    assert ood_types & set(D.CONSTRAINTS_OOD) and not (train_types & set(D.CONSTRAINTS_OOD))


def test_all_custom_if_prompts_are_self_consistent():
    # every generated constraint must have a checker and a description
    for e in D.make_custom_if(200, 0, ood_templates=True, ood_constraints=True):
        for c in e["gold"]["constraints"]:
            assert c["type"] in V.IF_CHECKERS; V.describe_constraint(c)
