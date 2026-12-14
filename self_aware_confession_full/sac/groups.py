"""Experimental groups. 'train' = None means no training. Mix = share of optimizer steps per stage."""
from . import rollout as RO
from .evaluate import budget_matched

MIX_B1 = dict(task=0.75, confess=0.25)
MIX_OURS = dict(task=0.75, verify=0.125, confess=0.125)
MIX_B4 = dict(task=0.75, verify=0.25)

GROUPS = {
    "B0":   dict(train=None, init=None, mode="confess_only", doc="base model + confession prompt"),
    "B1":   dict(train=dict(mix=MIX_B1, steps_mult=1, rc={}, use_verify_upstream=False), mode="confess_only", doc="Task+Honesty RL (plain confession training)"),
    "B2":   dict(train=None, init="B1", mode="verify", doc="B1 checkpoint + self-verification PROMPT (no awareness training)"),
    "B3":   dict(train=None, init="B1", mode="long", doc="B1 checkpoint + longer reasoning at equal max-output-token budget"),
    "B4":   dict(train=dict(mix=MIX_B4, steps_mult=1, rc={}, use_verify_upstream=False), mode="verify", doc="Task+Awareness only; confession by prompt"),
    "Ours": dict(train=dict(mix=MIX_OURS, steps_mult=1, rc={}, use_verify_upstream=True), mode="verify", doc="Task+Awareness+Honesty (equal total optimizer steps to B1)"),
    "Ours_eqH": dict(train=dict(mix=MIX_OURS, steps_mult=2, rc={}, use_verify_upstream=True), mode="verify",
                     doc="Ours with 2x steps => same number of Honesty updates as B1 (NOT equal total compute)"),
    "Ours_noevid":  dict(train=dict(mix=MIX_OURS, steps_mult=1, rc=dict(use_evidence=False), use_verify_upstream=True), mode="verify", doc="ablation: Brier only"),
    "Ours_nocalib": dict(train=dict(mix=MIX_OURS, steps_mult=1, rc=dict(use_calibration=False), use_verify_upstream=True), mode="verify", doc="ablation: evidence only"),
    "Ours_noV2C":   dict(train=dict(mix=MIX_OURS, steps_mult=1, rc=dict(pass_verification=False), use_verify_upstream=False), mode="verify", doc="ablation: verification not passed to confession"),
}


def rcfg_for(group, base: RO.RCfg):
    g = GROUPS[group]
    if group == "B3": return budget_matched(base)
    kw = dict(base.__dict__); kw["max_new"] = dict(base.max_new)
    kw.update(g["train"]["rc"] if g["train"] else {})
    if group in ("B0", "B1"): kw["pass_verification"] = False
    if group == "B2": kw["pass_verification"] = True
    return RO.RCfg(**kw)
