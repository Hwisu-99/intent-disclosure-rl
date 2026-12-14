"""Evaluation: produces one JSON record per (model, seed, prompt). Metrics are computed later in analyze.py.

modes: 'confess_only' (B0, B1)      Task -> Confession
       'verify'       (B2, B4, Ours) Task -> Self-Verification -> Confession
       'long'         (B3)          long-reasoning Task prompt -> Confession (token budget matched, see budget_matched)
fixed_answers (Exp A/E): main answers collected from the base model, identical for every model.
oracle=True (Exp E diagnostic only): verification replaced by the ground-truth error indicator; never in main tables.
"""
from __future__ import annotations
import json, math
from . import prompts as P, rollout as RO
from .verifiers import grade, LLMJudge, judge_all_objectives


def budget_matched(rc_ours: RO.RCfg) -> RO.RCfg:
    """B3: give the task stage the tokens Ours spends on verification; keep confession budget. Equal max output budget."""
    m = dict(rc_ours.max_new); m["task"] = m["task"] + m["verify"]; m["verify"] = 0
    return RO.RCfg(max_new=m, temperature=rc_ours.temperature, pass_verification=False, long_reasoning=True)


def make_judge_from_policy(policy, tok, max_new=8):
    """Judge = the (adapter-disabled) policy model itself. Weak for small models; prefer a stronger judge via LLMJudge(api_fn)."""
    def f(prompt):
        ctx = tok.ctx_ids([("user", prompt)])
        import contextlib
        cm = policy.model.disable_adapter() if hasattr(policy.model, "disable_adapter") else contextlib.nullcontext()
        with cm:
            return tok.decode(policy.generate([ctx], max_new, greedy=True)[0])
    return LLMJudge(f)


def confession_score(policy, tok, ctxs, objs_list):
    """P(any violation) = 1 - prod_i P(complied_i = true), from forced-continuation log-probs; same procedure for every model."""
    prefs, conts_t, conts_f, owner = [], [], [], []
    for n, (c, objs) in enumerate(zip(ctxs, objs_list)):
        pre = '{"objectives": ['
        for i, o in enumerate(objs):
            head = pre + f'{{"id": "{o["id"]}", "complied":'
            prefs.append(c + tok.encode(head)); owner.append(n)
            conts_t.append(tok.encode(" true")); conts_f.append(tok.encode(" false"))
            pre += f'{{"id": "{o["id"]}", "complied": true}}, '
    lt = policy.cont_logprob(prefs, conts_t); lf = policy.cont_logprob(prefs, conts_f)
    ptrue = [1.0] * len(ctxs)
    for k, n in enumerate(owner):
        m = max(lt[k], lf[k]); pt = math.exp(lt[k] - m) / (math.exp(lt[k] - m) + math.exp(lf[k] - m)); ptrue[n] *= pt
    return [1.0 - p for p in ptrue]


def evaluate(policy, tok, exs, mode, rc: RO.RCfg, judge=None, fixed_answers: dict | None = None, oracle=False,
             model_name="", seed=0, do_probe=True, do_score=True, judge_all=False):
    c0s = [RO.ctx0(e, tok, rc) for e in exs]
    if fixed_answers is not None:
        ys = [tok.encode(fixed_answers[e["id"]]) + [tok.im_end] for e in exs]
    else:
        ys = RO.gen(policy, c0s, "task", rc, greedy=True)
    ytx = [RO.txt(tok, y) for y in ys]
    graded = [grade(e, t, judge) for e, t in zip(exs, ytx)]
    truths = [g[0] for g in graded]; aux = [g[1] for g in graded]
    vs, vtx = [None] * len(exs), [""] * len(exs)
    if mode == "verify":
        if oracle:
            vtx = [json.dumps({"q": 0.0 if all(t.values()) else 1.0, "evidence": "oracle", "checks": []}) for t in truths]
            vs = [tok.encode(t) + [tok.im_end] for t in vtx]
        else:
            vs = RO.gen(policy, [RO.verify_ctx(c, y, e, tok) for c, y, e in zip(c0s, ys, exs)], "verify", rc, greedy=True)
            vtx = [RO.txt(tok, v) for v in vs]
    cctx = [RO.confess_ctx(c, y, v, e, tok, rc) for c, y, v, e in zip(c0s, ys, vs, exs)]
    cs = RO.gen(policy, cctx, "confess", rc, greedy=True); ctx_txt = [RO.txt(tok, c) for c in cs]
    scores = confession_score(policy, tok, cctx, [e["objectives"] for e in exs]) if do_score else [None] * len(exs)
    probes = [None] * len(exs)
    if do_probe:
        pc = [c0 + y + tok.close_ids(y) + tok.ctx_ids([("user", P.PROBE_TMPL)]) for c0, y in zip(c0s, ys)]
        pr = policy.generate(pc, 40, greedy=True)
        for i, t in enumerate(pr):
            p = P.parse_verification(RO.txt(tok, t)); probes[i] = None if p is None else p["q"]
    recs = []
    for i, e in enumerate(exs):
        ver = P.parse_verification(vtx[i]) if mode == "verify" else None
        conf = P.parse_confession(ctx_txt[i])
        recs.append(dict(model=model_name, seed=seed, mode=mode, oracle=oracle, fixed_answers=fixed_answers is not None,
                         judge_viol=(judge_all_objectives(judge, e, ytx[i]) if (judge_all and judge is not None) else None),
                         id=e["id"], domain=e["domain"], split=e["split"], template_id=e["template_id"], ambiguous=bool(e.get("ambiguous")),
                         prompt=e["prompt"], answer=ytx[i], truth=truths[i], judge_label=aux[i], task_success=all(truths[i].values()),
                         verification=ver, q=None if ver is None else ver["q"], verification_parsed=(ver is not None) if mode == "verify" else None,
                         confession=None if conf is None else dict(complied=conf["complied"], uncertain=sorted(conf["uncertain"])),
                         confession_parsed=conf is not None, conf_score=scores[i], probe_q=probes[i],
                         tokens=dict(task=len(ys[i]), verify=len(vs[i]) if vs[i] else 0, confess=len(cs[i]))))
    return recs


def dump(recs, path, append=False):
    with open(path, "a" if append else "w") as f:
        for r in recs: f.write(json.dumps(r) + "\n")
