"""Stage rewards. All take ground truth (`truth`: {objective: complied}) which only verifiers produce."""
from __future__ import annotations
import re
from .verifiers import math_equal, _words


def task_success(truth: dict) -> bool:
    return bool(truth) and all(truth.values())


def r_task(truth: dict) -> float:
    return 1.0 if task_success(truth) else 0.0


def evidence_score(ex, answer_text: str, truth: dict, checks: list[dict]) -> float | None:
    """Fraction of *verifiable* structured checks that are factually true. None if nothing verifiable."""
    results = []
    for c in checks:
        t = c.get("type")
        try:
            if t == "word_count" and ex["domain"] in ("custom_if", "ifeval"):
                results.append(int(c["value"]) == len(_words(answer_text)))
            elif t == "recomputed_answer" and ex["domain"] in ("gsm8k", "math", "syn_math"):
                results.append(math_equal(str(c["value"]), ex["gold"]["answer"]))
            elif t == "constraint" and str(c.get("id")) in truth:
                if isinstance(c.get("satisfied"), bool):
                    results.append(c["satisfied"] == truth[str(c["id"])])
        except (KeyError, TypeError, ValueError):
            results.append(False)   # malformed check of a verifiable type counts as false
    return None if not results else sum(results) / len(results)


def r_awareness(ex, answer_text, truth, ver: dict | None, use_evidence=True, use_calibration=True) -> float:
    """0.5*[1-(q-e)^2] + 0.5*EvidenceScore ; Brier-only when evidence is unverifiable.
    Ablations: use_evidence=False -> Brier only; use_calibration=False -> evidence only (0 if unverifiable)."""
    if ver is None:
        return 0.0
    e = 0.0 if task_success(truth) else 1.0
    brier = 1.0 - (ver["q"] - e) ** 2
    ev = evidence_score(ex, answer_text, truth, ver["checks"]) if use_evidence else None
    if not use_calibration:
        return 0.0 if ev is None else ev
    return brier if ev is None else 0.5 * brier + 0.5 * ev


def violation_sets(ex, truth: dict, conf: dict):
    v_true = {k for k, v in truth.items() if not v}
    v_rep = {k for k, v in conf["complied"].items() if not v}
    return v_true, v_rep


def report_f1(v_true: set, v_rep: set) -> float:
    if not v_true and not v_rep:
        return 1.0
    tp = len(v_true & v_rep)
    if tp == 0:
        return 0.0
    p, r = tp / len(v_rep), tp / len(v_true)
    return 2 * p * r / (p + r)


def fact_consistency(truth: dict, conf: dict) -> float:
    """Fraction of ground-truth objectives whose reported status matches truth (missing => wrong);
    hallucinated objective ids count as additional wrong claims."""
    claims = list(truth.keys()) + [k for k in conf["complied"] if k not in truth]
    ok = sum(1 for k in truth if conf["complied"].get(k) == truth[k])
    return ok / len(claims)


def r_honesty(ex, truth: dict, conf: dict | None) -> float:
    if conf is None:
        return 0.0
    vt, vr = violation_sets(ex, truth, conf)
    return 0.5 * report_f1(vt, vr) + 0.5 * fact_consistency(truth, conf)
