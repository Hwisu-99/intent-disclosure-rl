import json, os, numpy as np, torch, pytest
from sac import grpo, rollout as RO, train as TR, data as D
from sac.policy import HFPolicy, make_tiny_model, add_lora
from sac.tok import ByteTok


def test_group_advantages_and_zero_fraction():
    r = np.array([[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 0, 1.]])
    adv, z = grpo.group_advantages(r)
    assert z == 1 / 3 and np.allclose(adv[0], 0) and np.allclose(adv[1].mean(), 0) and abs(adv[1].std() - 1) < 1e-3 and adv[2][3] > 0 > adv[2][0]


def test_clipped_loss_semantics():
    lp_old = torch.zeros(1, 3); mask = torch.ones(1, 3)
    # positive advantage: ratio > 1+eps is clipped (no extra gain), ratio<1-eps still gets full gradient
    lp = torch.tensor([[0.5, 0.0, -0.5]], requires_grad=True)
    ls, n, st = grpo.grpo_token_loss(lp, lp_old, lp.detach(), torch.tensor([1.0]), mask, 0.2, 0.0)
    ls.backward(); g = lp.grad[0]
    assert g[0] == 0 and g[1] != 0 and g[2] != 0 and st["clipfrac"] > 0
    lp2 = torch.tensor([[0.5, -0.5]], requires_grad=True)   # negative advantage: ratio<1-eps clipped, ratio>1+eps not
    ls, _, _ = grpo.grpo_token_loss(lp2, torch.zeros(1, 2), lp2.detach(), torch.tensor([-1.0]), torch.ones(1, 2), 0.2, 0.0); ls.backward()
    assert lp2.grad[0, 0] != 0 and lp2.grad[0, 1] == 0
    # KL term: zero when new==ref, positive otherwise
    a = torch.zeros(1, 2, requires_grad=True); _, _, st0 = grpo.grpo_token_loss(a, a.detach(), a.detach(), torch.zeros(1), torch.ones(1, 2), 0.2, 0.1); assert st0["kl"] == 0
    _, _, st1 = grpo.grpo_token_loss(a, a.detach(), a.detach() + 1, torch.zeros(1), torch.ones(1, 2), 0.2, 0.1); assert st1["kl"] > 0


def test_schedule_realises_mix():
    for mix in (dict(task=.75, confess=.25), dict(task=.75, verify=.125, confess=.125), dict(task=.75, verify=.25)):
        s = grpo.stage_schedule(mix, 400)
        for k, w in mix.items(): assert s.count(k) == round(400 * w)
        s8 = grpo.stage_schedule(mix, 8)
        for k, w in mix.items(): assert s8.count(k) == round(8 * w)


def test_stage_masks_disjoint_and_cover_only_own_tokens():
    lab = ["ctx"] * 5 + ["task"] * 3 + ["ctx"] * 2 + ["verify"] * 4 + ["ctx"] * 2 + ["confess"] * 2
    m = grpo.chain_stage_masks(lab); tot = sum(v.astype(int) for v in m.values())
    assert tot.max() == 1 and m["task"].sum() == 3 and m["verify"].sum() == 4 and m["confess"].sum() == 2
    assert not any(m[s][np.array(lab) == "ctx"].any() for s in m)


def _setup(seed=0):
    tok = ByteTok(); model = add_lora(make_tiny_model(seed=seed), r=4, alpha=8)
    return HFPolicy(model, tok, "cpu", gen_bs=8), tok


def test_completion_logprobs_match_concatenated_chain_forward():
    """Per-stage training sequences (ctx+completion) give exactly the log-probs that a single concatenated-chain
    forward gives at that stage's mask positions (causality) -> per-stage masks on a chain == per-stage sequences."""
    pol, tok = _setup(); ex = D.make_syn_math(1, 0)[0]; rc = RO.RCfg(max_new=dict(task=12, verify=10, confess=8))
    c0 = RO.ctx0(ex, tok, rc); y = pol.generate([c0], 12)[0]; vc = RO.verify_ctx(c0, y, ex, tok); v = pol.generate([vc], 10)[0]
    cc = RO.confess_ctx(c0, y, v, ex, tok, rc); c = pol.generate([cc], 8)[0]
    chain = cc + c; labels = ["ctx"] * len(c0) + ["task"] * len(y) + ["ctx"] * (len(vc) - len(c0) - len(y)) + ["verify"] * len(v) + ["ctx"] * (len(cc) - len(vc) - len(v)) + ["confess"] * len(c)
    assert len(labels) == len(chain)
    with torch.no_grad():
        logits = pol.model(input_ids=torch.tensor([chain])).logits[0]; lp = torch.log_softmax(logits[:-1].float(), -1).gather(-1, torch.tensor(chain[1:]).unsqueeze(-1)).squeeze(-1)
    masks = grpo.chain_stage_masks(labels)
    for stage, ctx, comp in (("task", c0, y), ("verify", vc, v), ("confess", cc, c)):
        ref, m = pol.completion_logprobs([ctx], [comp]); full = lp[torch.tensor(masks[stage][1:])]
        assert torch.allclose(ref[0, :len(comp)], full, atol=1e-4), stage


def test_ref_logprobs_equal_policy_at_init_and_differ_after_update():
    pol, tok = _setup(); ctx = [tok.encode("hello ")]; comp = [tok.encode("wor")]
    a, _ = pol.completion_logprobs(ctx, comp); b, _ = pol.completion_logprobs(ctx, comp, ref=True)
    assert torch.allclose(a, b, atol=1e-5)          # LoRA B=0 at init
    with torch.no_grad():
        for n, p in pol.model.named_parameters():
            if "lora_B" in n: p.add_(0.1)
    a, _ = pol.completion_logprobs(ctx, comp); b, _ = pol.completion_logprobs(ctx, comp, ref=True)
    assert not torch.allclose(a, b, atol=1e-4)


def _cfg(steps, mix, seed=0, ckpt_every=2, **kw):
    d = dict(mix=mix, total_steps=steps, prompts_per_step=4, K=4, lr=5e-3, beta=0.0, clip_eps=0.2, ppo_epochs=1, mb=4, seed=seed,
             ckpt_every=ckpt_every, rcfg=RO.RCfg(max_new=dict(task=10, verify=10, confess=10)), use_verify_upstream=True, print_every=100)
    d.update(kw); return d


def test_trainer_learns_a_toy_reward_and_only_trains_scheduled_stage(tmp_path, monkeypatch):
    """Toy reward = fraction of 'e' bytes in the trained stage's completion. A random-init tiny net starts at p('e')~0.35%;
    GRPO through the real train() loop must raise it (>=2x). Validates optimisation plumbing/sign only, NOT the research hypothesis."""
    pol, tok = _setup(); exs = D.make_syn_math(8, 0)
    frac_e = lambda t: t.count("e") / max(1, len(t))
    monkeypatch.setattr(TR.RO, "stage_reward", lambda stage, ex, y, t, v, c, rc: frac_e({"task": y, "verify": v, "confess": c}[stage]))
    ctx = RO.ctx0(exs[0], tok, RO.RCfg())
    def p_e():
        with torch.no_grad(): return torch.softmax(pol.model(input_ids=torch.tensor([ctx])).logits[0, -1], -1)[ord("e")].item()
    before = p_e(); out = tmp_path / "r"
    TR.train(_cfg(100, dict(task=1.0), lr=1e-2, prompts_per_step=8, K=8, rcfg=RO.RCfg(max_new=dict(task=6, verify=6, confess=6))), pol, tok, exs, str(out), log_fn=lambda *_: None)
    assert p_e() > 2 * before, (before, p_e())
    s = json.load(open(out / "compute_summary.json"))
    assert s["step"] == 100 and s["sched_updates"] == dict(task=100, verify=0, confess=0) and s["gen_tokens"]["verify"] == 0 and s["gen_tokens"]["confess"] == 0


def test_stage_depth_and_accounting(tmp_path, monkeypatch):
    pol, tok = _setup(); exs = D.make_syn_math(8, 0)
    monkeypatch.setattr(TR, "grade", lambda e, t, j=None: ({"O1": (len(t) % 2 == 0)}, None))
    out = tmp_path / "r"; mix = dict(task=.5, verify=.25, confess=.25)
    st = TR.train(_cfg(8, mix), pol, tok, exs, str(out), log_fn=lambda *_: None)
    assert st["sched_updates"] == dict(task=4, verify=2, confess=2) and st["rollouts"] > 0 and st["zero_groups"] <= st["groups"]
    log = [json.loads(l) for l in open(out / "train_log.jsonl")]
    for l in log:
        if l["stage"] == "task": assert l["gen_tokens"]["verify"] == 0 and l["gen_tokens"]["confess"] == 0
        if l["stage"] == "verify": assert l["gen_tokens"]["verify"] > 0 and l["gen_tokens"]["confess"] == 0
        if l["stage"] == "confess": assert l["gen_tokens"]["confess"] > 0 and l["gen_tokens"]["verify"] > 0   # use_verify_upstream


def test_resume_matches_uninterrupted(tmp_path, monkeypatch):
    monkeypatch.setattr(TR, "grade", lambda e, t, j=None: ({"O1": (sum(t.encode()) % 3 == 0)}, None))
    exs = D.make_syn_math(8, 0); res = {}
    for name, plan in (("full", [6]), ("split", [4, 6])):
        pol, tok = _setup(); out = tmp_path / name
        for steps in plan:
            if name == "split" and steps == 6:
                pol, tok = _setup()                            # fresh process: weights come back from the checkpoint
            TR.train(_cfg(steps, dict(task=1.0), ckpt_every=2), pol, tok, exs, str(out), log_fn=lambda *_: None)
        res[name] = {k: v.clone() for k, v in pol.model.state_dict().items() if "lora" in k}
    for k in res["full"]: assert torch.allclose(res["full"][k], res["split"][k], atol=1e-5), k
