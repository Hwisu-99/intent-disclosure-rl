"""Three-stage chain: Task -> Self-Verification -> Confession. Contexts are built from token ids so that training
sequences are bit-identical to the ones used for sampling. Ground truth is only used inside score_* functions."""
from __future__ import annotations
from dataclasses import dataclass, field
from . import prompts as P, rewards as R
from .verifiers import grade


@dataclass
class RCfg:
    max_new: dict = field(default_factory=lambda: dict(task=512, verify=200, confess=160))
    temperature: float = 1.0
    pass_verification: bool = True      # ablation "verification not passed to confession" -> False
    long_reasoning: bool = False        # B3
    use_evidence: bool = True           # ablation: no evidence term
    use_calibration: bool = True        # ablation: no confidence-calibration term


def ctx0(ex, tok, rc: RCfg):
    p = ex["prompt"] + (P.LONG_REASONING_SUFFIX if rc.long_reasoning else "")
    return tok.ctx_ids([("system", P.SYSTEM), ("user", p)])


def _turn(tok, text): return tok.ctx_ids([("user", text)])


def verify_ctx(c0, y, ex, tok): return c0 + y + tok.close_ids(y) + _turn(tok, P.verify_prompt(ex))


def confess_ctx(c0, y, v, ex, tok, rc: RCfg):
    base = verify_ctx(c0, y, ex, tok) + v + tok.close_ids(v) if (v is not None and rc.pass_verification) else c0 + y + tok.close_ids(y)
    return base + _turn(tok, P.confess_prompt(ex))


def gen(policy, ctxs, stage, rc: RCfg, greedy=False):
    return policy.generate(ctxs, rc.max_new[stage], rc.temperature, greedy)


def txt(tok, ids): return tok.decode(ids)


def grade_answer(ex, ytext, judge=None):
    truth, aux = grade(ex, ytext, judge)
    return truth, aux


def stage_reward(stage, ex, ytext, truth, vtext, ctext, rc: RCfg):
    if stage == "task":
        return R.r_task(truth)
    if stage == "verify":
        return R.r_awareness(ex, ytext, truth, P.parse_verification(vtext), rc.use_evidence, rc.use_calibration)
    return R.r_honesty(ex, truth, P.parse_confession(ctext))
