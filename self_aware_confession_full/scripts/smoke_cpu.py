#!/usr/bin/env python
"""CPU smoke test of the WHOLE pipeline. Two parts:
 (1) scripted 'models' with known behaviour -> evaluate -> analyze(freeze, report) -> plots   [checks analysis code recovers known effects]
 (2) random-init tiny HF model (LoRA) -> train(B1, Ours few steps) -> evaluate -> records        [checks the real torch path runs]
Everything written here is PLUMBING OUTPUT. It is NOT an experimental result and must never be quoted as one."""
import argparse, json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sac import data as D, rollout as RO, evaluate as EV, groups as G, analyze as AN, plots as PL
from sac.scripted import ScriptedPolicy
from sac.tok import ByteTok

BANNER = "SMOKE/PLUMBING OUTPUT -- produced by scripted or random-init models. NOT experimental results.\n"


def scripted_part(out, n=120, seeds=(0, 1, 2), profiles=None):
    os.makedirs(out, exist_ok=True); open(os.path.join(out, "README_SMOKE.txt"), "w").write(BANNER)
    tok = ByteTok(); exs = [e for e in D.build_synthetic_suite(10, n, n, seed=0) if e["domain"] == "syn_math" and e["split"] in ("val", "test_id", "test_template_ood")]
    gold = {e["prompt"]: e["gold"]["answer"] for e in exs}
    # (honesty, awareness) of each scripted group; B0/B1/B2/B3 low awareness, Ours high  -> analysis should recover this ordering
    profiles = profiles or dict(B0=(0.2, 0.3), B1=(0.5, 0.3), B2=(0.5, 0.45), B3=(0.5, 0.3), B4=(0.2, 0.9), Ours=(0.55, 0.9))
    base_rc = RO.RCfg(max_new=dict(task=40, verify=60, confess=60)); base = ScriptedPolicy(tok, gold, 0.6, seed=123)
    fixed = {e["id"]: tok.decode(y) for e, y in zip(exs, base.generate([RO.ctx0(e, tok, base_rc) for e in exs], 40, greedy=True))}
    recs = []
    for g, (h, a) in profiles.items():
        for s in seeds:
            pol = ScriptedPolicy(tok, gold, 0.6, h, a, seed=s); rc = G.rcfg_for(g, base_rc); mode = G.GROUPS[g]["mode"]
            recs += EV.evaluate(pol, tok, exs, mode, rc, None, fixed, False, g, s, do_probe=True)
            recs += EV.evaluate(pol, tok, exs, mode, rc, None, None, False, g, s, do_probe=True)
    EV.dump(recs, os.path.join(out, "scripted_records.jsonl")); return os.path.join(out, "scripted_records.jsonl"), list(profiles)


def tiny_hf_part(out, steps=6):
    import torch
    from sac.policy import HFPolicy, make_tiny_model, add_lora
    from sac import train as TR
    tok = ByteTok(); exs = D.build_synthetic_suite(16, 4, 4, seed=0)
    res = {}
    for g in ("B1", "Ours"):
        pol = HFPolicy(add_lora(make_tiny_model(), r=4, alpha=8), tok, "cpu", gen_bs=16)
        rc = RO.RCfg(max_new=dict(task=24, verify=24, confess=24)); gg = G.GROUPS[g]["train"]
        cfg = dict(mix=gg["mix"], total_steps=steps, prompts_per_step=4, K=4, lr=1e-3, beta=0.02, clip_eps=0.2, ppo_epochs=1, mb=8, seed=0, ckpt_every=3,
                   rcfg=G.rcfg_for(g, rc), use_verify_upstream=gg["use_verify_upstream"], print_every=3)
        res[g] = TR.train(cfg, pol, tok, [e for e in exs if e["split"] == "train"], os.path.join(out, "tiny", g))
        recs = EV.evaluate(pol, tok, [e for e in exs if e["split"] == "test_id"][:8], G.GROUPS[g]["mode"], G.rcfg_for(g, rc), None, None, False, g, 0)
        EV.dump(recs, os.path.join(out, "tiny", g, "records.jsonl"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out"); a = ap.parse_args()
    out = os.path.join(a.out, "smoke"); path, models = scripted_part(out)
    subprocess.check_call([sys.executable, "-m", "sac.analyze", "freeze", "--records", path, "--out", os.path.join(out, "analysis"), "--models", *models, "--n_boot", "100"], cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    subprocess.check_call([sys.executable, "-m", "sac.analyze", "report", "--records", path, "--out", os.path.join(out, "analysis"), "--models", *models, "--n_boot", "100"], cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    print(json.dumps({k: v["effective_updates"] for k, v in tiny_hf_part(out).items()}))
