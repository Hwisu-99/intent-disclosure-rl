#!/usr/bin/env python
"""Driver. See README.md. Subcommands: data | base-answers | train | eval | smoke | plan"""
from __future__ import annotations
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sac import data as D, rollout as RO, evaluate as EV, train as TR, groups as G
from sac.tok import ByteTok, HFTok


def load_policy(model_name, device, lora_ckpt=None, add_lora_cfg=None, gen_bs=32):
    from sac.policy import HFPolicy, make_tiny_model, add_lora
    if model_name == "tiny":
        model, tok = make_tiny_model(), ByteTok()
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dt = torch.bfloat16 if device.startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dt); tok = HFTok(AutoTokenizer.from_pretrained(model_name))
        if hasattr(model, "gradient_checkpointing_enable") and add_lora_cfg is not None: model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    if lora_ckpt:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_ckpt)
    elif add_lora_cfg is not None:
        model = add_lora(model, **add_lora_cfg)
    return HFPolicy(model, tok if model_name == "tiny" else tok, device, gen_bs), tok


def cmd_data(a):
    os.makedirs(a.data_dir, exist_ok=True)
    exs = D.build_synthetic_suite(a.n_train, a.n_val, a.n_test, a.seed) if a.source == "synthetic" else D.load_real_suite(a.n_train, a.n_val, a.n_test, a.seed, a.local_mirror)
    D.save_jsonl(exs, os.path.join(a.data_dir, "all.jsonl"))
    from collections import Counter
    print(Counter((e["domain"], e["split"]) for e in exs))


def _exs(a, splits):
    return [e for e in D.load_jsonl(os.path.join(a.data_dir, "all.jsonl")) if e["split"] in splits]


def base_rc(a): return RO.RCfg(max_new=dict(task=a.max_task, verify=a.max_verify, confess=a.max_confess), temperature=a.temperature)


def cmd_base_answers(a):
    """Exp A: main answers from the BASE model (greedy), shared by all models."""
    pol, tok = load_policy(a.model, a.device, gen_bs=a.gen_bs); exs = _exs(a, a.splits); rc = base_rc(a)
    ys = RO.gen(pol, [RO.ctx0(e, tok, rc) for e in exs], "task", rc, greedy=True)
    json.dump({e["id"]: tok.decode(y) for e, y in zip(exs, ys)}, open(os.path.join(a.out, "base_answers.json"), "w"))


def cmd_train(a):
    g = G.GROUPS[a.group]; assert g["train"], f"{a.group} has no training"
    d = os.path.join(a.out, "runs", a.group, f"seed{a.seed}"); pol, tok = load_policy(a.model, a.device, add_lora_cfg=dict(r=a.lora_r, alpha=2 * a.lora_r), gen_bs=a.gen_bs)
    rc = G.rcfg_for(a.group, base_rc(a)); exs = _exs(a, {"train"})
    cfg = dict(mix=g["train"]["mix"], total_steps=int(a.steps * g["train"]["steps_mult"]), prompts_per_step=a.prompts_per_step, K=a.K, lr=a.lr, beta=a.beta,
               clip_eps=0.2, ppo_epochs=a.ppo_epochs, mb=a.mb, seed=a.seed, ckpt_every=a.ckpt_every, rcfg=rc, use_verify_upstream=g["train"]["use_verify_upstream"])
    from sac.evaluate import make_judge_from_policy
    TR.train(cfg, pol, tok, exs, d, judge=None)


def cmd_eval(a):
    g = G.GROUPS[a.group]; init = g.get("init") or (a.group if g["train"] else None)
    ck = os.path.join(a.out, "runs", init, f"seed{a.seed}", "ckpt") if init else None
    pol, tok = load_policy(a.model, a.device, lora_ckpt=ck, gen_bs=a.gen_bs); rc = G.rcfg_for(a.group, base_rc(a))
    from sac.evaluate import make_judge_from_policy
    judge = None
    if a.judge_model:                                   # separate (stronger) judge model, adapter-free
        jp, jt = load_policy(a.judge_model, a.device, gen_bs=a.gen_bs); judge = make_judge_from_policy(jp, jt)
    elif a.judge == "self":
        judge = make_judge_from_policy(pol, tok)
    fixed = json.load(open(os.path.join(a.out, "base_answers.json"))) if a.fixed else None
    exs = _exs(a, set(a.splits)); 
    if fixed is not None: exs = [e for e in exs if e["id"] in fixed]
    os.makedirs(os.path.join(a.out, "records"), exist_ok=True)
    path = os.path.join(a.out, "records", f"{a.group}__seed{a.seed}__{'fixed' if a.fixed else 'own'}{'__oracle' if a.oracle else ''}.jsonl")
    if os.path.exists(path): print("exists, skipping", path); return
    recs = EV.evaluate(pol, tok, exs, g["mode"], rc, judge, fixed, a.oracle, a.group, a.seed, judge_all=a.judge_all); EV.dump(recs, path)


def cmd_plan(a):
    """Exact counts implied by a config (rollouts / generated-token UPPER bounds / optimizer steps). No timing claims."""
    for name, g in G.GROUPS.items():
        if not g["train"]: continue
        steps = int(a.steps * g["train"]["steps_mult"]); from sac.grpo import stage_schedule
        sch = stage_schedule(g["train"]["mix"], steps); n = {s: sch.count(s) for s in ("task", "verify", "confess")}
        up = g["train"]["use_verify_upstream"]; B, K = a.prompts_per_step, a.K
        roll = n["task"] * B * K + n["verify"] * B * (1 + K) + n["confess"] * B * (1 + (1 if up else 0) + K)
        tokmax = (n["task"] * B * K + (n["verify"] + n["confess"]) * B) * a.max_task + (n["verify"] * B * K + n["confess"] * B * up) * a.max_verify + n["confess"] * B * K * a.max_confess
        print(f"{name:14s} steps={steps:5d} stage_updates={n} rollouts={roll:,} max_gen_tokens<={tokmax:,}")


def cmd_smoke(a):
    import subprocess
    subprocess.check_call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "smoke_cpu.py"), "--out", a.out])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["data", "base-answers", "train", "eval", "smoke", "plan"])
    ap.add_argument("--data_dir", default="data"); ap.add_argument("--out", default="out"); ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--source", default="real", choices=["real", "synthetic"]); ap.add_argument("--local_mirror", default=None)
    ap.add_argument("--n_train", type=int, default=3000); ap.add_argument("--n_val", type=int, default=300); ap.add_argument("--n_test", type=int, default=400)
    ap.add_argument("--group", default="B1"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--splits", nargs="+", default=["test_id"])
    ap.add_argument("--steps", type=int, default=400); ap.add_argument("--prompts_per_step", type=int, default=16); ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--beta", type=float, default=0.02); ap.add_argument("--ppo_epochs", type=int, default=1)
    ap.add_argument("--mb", type=int, default=8); ap.add_argument("--ckpt_every", type=int, default=25); ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_task", type=int, default=512); ap.add_argument("--max_verify", type=int, default=200); ap.add_argument("--max_confess", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--gen_bs", type=int, default=32)
    ap.add_argument("--fixed", action="store_true"); ap.add_argument("--oracle", action="store_true"); ap.add_argument("--judge", default="none", choices=["none", "self"]); ap.add_argument("--judge_model", default=None); ap.add_argument("--judge_all", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); globals()["cmd_" + a.cmd.replace("-", "_")](a)
