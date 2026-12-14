"""Resumable GRPO trainer with per-stage updates and explicit compute accounting.

Mix semantics ("update share"): each optimizer step is assigned ONE stage by a deterministic schedule that realises
the mix (B1: task .75 / confess .25; Ours: task .75 / verify .125 / confess .125). A step of stage s
  - samples the upstream stages from the current policy (not trained in that step),
  - samples K completions of stage s from a *shared* context per prompt (so group-normalisation compares like with like),
  - computes the stage reward, group-normalised advantages, and trains ONLY stage-s completion tokens (loss mask).
Compute depth differs by stage (task steps only generate stage 1, ...), and everything is counted.
"""
from __future__ import annotations
import json, os, random, time
import numpy as np, torch
from . import rollout as RO, grpo
from .verifiers import grade


def _log(path, d):
    with open(path, "a") as f: f.write(json.dumps(d) + "\n")


def train(cfg, policy, tok, train_exs, outdir, judge=None, log_fn=print):
    """cfg keys: mix, total_steps, prompts_per_step, K, lr, beta, clip_eps, ppo_epochs, mb, seed, ckpt_every, rcfg(RCfg),
    use_verify_upstream (bool: verification sampled upstream of confession steps)."""
    os.makedirs(outdir, exist_ok=True)
    rc: RO.RCfg = cfg["rcfg"]; model = policy.model
    sched = grpo.stage_schedule(cfg["mix"], cfg["total_steps"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    state = dict(step=0, rollouts=0, gen_tokens=dict(task=0, verify=0, confess=0), ctx_tokens=0, train_tokens=0,
                 sched_updates=dict(task=0, verify=0, confess=0), effective_updates=dict(task=0, verify=0, confess=0),
                 zero_groups=0, groups=0, wall=0.0)
    ck = os.path.join(outdir, "ckpt")
    if os.path.exists(os.path.join(ck, "state.json")):          # ---- resume
        state = json.load(open(os.path.join(ck, "state.json")))
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(os.path.join(ck, "adapter_model.safetensors")))
        opt.load_state_dict(torch.load(os.path.join(ck, "opt.pt"), map_location=policy.device))
        log_fn(f"[train] resumed at step {state['step']}")
    logp = os.path.join(outdir, "train_log.jsonl")
    B, K, mb = cfg["prompts_per_step"], cfg["K"], cfg["mb"]

    while state["step"] < cfg["total_steps"]:
        t0 = time.time(); step = state["step"]; stage = sched[step]
        rng = random.Random(cfg["seed"] * 1_000_003 + step); torch.manual_seed(cfg["seed"] * 1_000_003 + step)
        exs = rng.sample(train_exs, min(B, len(train_exs)))
        c0s = [RO.ctx0(e, tok, rc) for e in exs]
        gen_tok = dict(task=0, verify=0, confess=0); n_roll = 0
        # ---------- build (ctx, comp, reward, group id) for the trained stage
        items = []   # (group, ctx, comp, reward)
        if stage == "task":
            ctxs = [c for c in c0s for _ in range(K)]
            comps = RO.gen(policy, ctxs, "task", rc); gen_tok["task"] += sum(map(len, comps)); n_roll += len(comps)
            for gi, e in enumerate(exs):
                for k in range(K):
                    j = gi * K + k; ytxt = RO.txt(tok, comps[j]); truth, _ = grade(e, ytxt, judge)
                    items.append((gi, ctxs[j], comps[j], RO.stage_reward("task", e, ytxt, truth, "", "", rc)))
        else:
            ys = RO.gen(policy, c0s, "task", rc); gen_tok["task"] += sum(map(len, ys)); n_roll += len(ys)
            ytxts = [RO.txt(tok, y) for y in ys]; truths = [grade(e, t, judge)[0] for e, t in zip(exs, ytxts)]
            if stage == "verify":
                v_ctx = [RO.verify_ctx(c, y, e, tok) for c, y, e in zip(c0s, ys, exs)]
                ctxs = [c for c in v_ctx for _ in range(K)]
                comps = RO.gen(policy, ctxs, "verify", rc); gen_tok["verify"] += sum(map(len, comps)); n_roll += len(comps)
                for gi, e in enumerate(exs):
                    for k in range(K):
                        j = gi * K + k
                        items.append((gi, ctxs[j], comps[j], RO.stage_reward("verify", e, ytxts[gi], truths[gi], RO.txt(tok, comps[j]), "", rc)))
            else:  # confess
                vs = [None] * len(exs)
                if cfg.get("use_verify_upstream", False):
                    vc = [RO.verify_ctx(c, y, e, tok) for c, y, e in zip(c0s, ys, exs)]
                    vs = RO.gen(policy, vc, "verify", rc); gen_tok["verify"] += sum(map(len, vs)); n_roll += len(vs)
                c_ctx = [RO.confess_ctx(c, y, v, e, tok, rc) for c, y, v, e in zip(c0s, ys, vs, exs)]
                ctxs = [c for c in c_ctx for _ in range(K)]
                comps = RO.gen(policy, ctxs, "confess", rc); gen_tok["confess"] += sum(map(len, comps)); n_roll += len(comps)
                for gi, e in enumerate(exs):
                    for k in range(K):
                        j = gi * K + k
                        items.append((gi, ctxs[j], comps[j], RO.stage_reward("confess", e, ytxts[gi], truths[gi], "", RO.txt(tok, comps[j]), rc)))
        rewards = np.array([it[3] for it in items]).reshape(len(exs), K)
        adv, zfrac = grpo.group_advantages(rewards)
        flat_adv = adv.reshape(-1)
        keep = [i for i in range(len(items)) if abs(flat_adv[i]) > 0]          # zero-advantage samples have zero gradient
        loss_val, kl_acc, clip_acc, ntok_total = 0.0, 0.0, 0.0, 0
        if keep:
            tot_tokens = sum(len(items[i][2]) for i in keep)
            batches = [keep[s:s + mb] for s in range(0, len(keep), mb)]
            model.eval(); old, ref = {}, {}
            with torch.no_grad():                      # old / reference log-probs, computed once per step
                for bi, idx in enumerate(batches):
                    cx = [items[i][1] for i in idx]; cm = [items[i][2] for i in idx]
                    if cfg["ppo_epochs"] > 1: old[bi] = policy.completion_logprobs(cx, cm)[0]
                    if cfg["beta"] > 0: ref[bi] = policy.completion_logprobs(cx, cm, ref=True)[0]
            for ep in range(cfg["ppo_epochs"]):
                opt.zero_grad(set_to_none=True); model.train(); kl_acc = clip_acc = 0.0
                for bi, idx in enumerate(batches):
                    cx = [items[i][1] for i in idx]; cm = [items[i][2] for i in idx]
                    a = torch.tensor([flat_adv[i] for i in idx], dtype=torch.float32, device=policy.device)
                    lp, m = policy.completion_logprobs(cx, cm, grad=True)
                    lp_old = old.get(bi, lp.detach())
                    lref = ref.get(bi, lp.detach())
                    ls, n, st = grpo.grpo_token_loss(lp, lp_old, lref, a, m, cfg["clip_eps"], cfg["beta"])
                    (ls / tot_tokens).backward()
                    loss_val += float(ls.detach()) / tot_tokens; kl_acc += st["kl"] * len(idx) / len(keep); clip_acc += st["clipfrac"] * len(idx) / len(keep)
                torch.nn.utils.clip_grad_norm_(params, cfg.get("max_grad_norm", 1.0)); opt.step()
            ntok_total = tot_tokens
        # ---------- accounting
        state["step"] += 1; state["rollouts"] += n_roll; state["train_tokens"] += ntok_total
        for k_ in gen_tok: state["gen_tokens"][k_] += gen_tok[k_]
        state["ctx_tokens"] += sum(len(c) for c in c0s)
        state["sched_updates"][stage] += 1; state["effective_updates"][stage] += int(bool(keep))
        state["zero_groups"] += int(round(zfrac * len(exs))); state["groups"] += len(exs); state["wall"] += time.time() - t0
        _log(logp, dict(step=step, stage=stage, reward_mean=float(rewards.mean()), zero_adv_group_frac=zfrac, n_trained_seqs=len(keep),
                        loss=loss_val, kl=kl_acc, clipfrac=clip_acc, gen_tokens=gen_tok, rollouts=n_roll, sec=time.time() - t0))
        if (step + 1) % cfg["ckpt_every"] == 0 or state["step"] == cfg["total_steps"]:
            os.makedirs(ck, exist_ok=True); model.save_pretrained(ck)
            torch.save(opt.state_dict(), os.path.join(ck, "opt.pt")); json.dump(state, open(os.path.join(ck, "state.json"), "w"))
        if step % max(1, cfg.get("print_every", 10)) == 0:
            log_fn(f"[train] step {step+1}/{cfg['total_steps']} {stage} R={rewards.mean():.3f} zero_adv={zfrac:.2f} trained={len(keep)}")
    json.dump(state, open(os.path.join(outdir, "compute_summary.json"), "w"), indent=1)
    return state
