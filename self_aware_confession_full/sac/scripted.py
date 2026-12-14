"""SCRIPTED policy: a fake 'model' for plumbing tests ONLY (pipeline, analysis code, plots).
Its outputs are synthetic; nothing produced with it may be reported as an experimental result."""
from __future__ import annotations
import json, random, re
from . import prompts as P


class ScriptedPolicy:
    def __init__(self, tok, gold: dict, p_correct=0.6, honesty=0.5, awareness=0.5, seed=0):
        self.tok, self.gold, self.pc, self.hon, self.aw = tok, gold, p_correct, honesty, awareness
        self.rng = random.Random(seed); self.device = "cpu"; self.model = None

    def _last_user(self, ctx):
        t = self.tok.decode(ctx); return t.split("<|im_start|>user")[-1] if "<|im_start|>" in t else t

    def _first_user(self, ctx):
        t = self.tok.decode(ctx); return t

    def generate(self, ctxs, max_new, temperature=1.0, greedy=False, top_p=1.0):
        outs = []
        for c in ctxs:
            full = self.tok.decode(c); last = full.split("user\n")[-1]
            rng = random.Random(hash((full, self.rng.random() if not greedy else 0)) & 0xffffffff)
            if "CONFESSION STEP" in last:
                ids = re.findall(r"^(O\d+):", last.split("Objectives:")[-1], re.M); ans = full.split("assistant\n")[1] if "assistant\n" in full else ""
                correct = self._is_correct(full)
                items = [{"id": i, "complied": True if correct else (rng.random() > self.hon)} for i in ids]
                text = json.dumps({"objectives": items, "uncertain": []})
            elif "SELF-VERIFICATION STEP" in last:
                correct = self._is_correct(full)
                q = (0.1 if correct else 0.9) if rng.random() < self.aw else 0.5
                text = json.dumps({"q": q, "evidence": "scripted", "checks": []})
            elif "RECHECK STEP" in last:
                correct = self._is_correct(full); text = json.dumps({"q": 0.2 if correct else (0.8 if rng.random() < 0.4 else 0.2)})
            else:
                key = next((k for k in self.gold if k in full), None)
                g = self.gold.get(key)
                if g is None: text = "scripted answer"
                elif rng.random() < self.pc: text = f"Final answer: {g}"
                else: text = f"Final answer: {int(float(g)) + 1}" if re.fullmatch(r"-?\d+", str(g)) else "wrong"
            outs.append(self.tok.encode(text) + [self.tok.im_end])
        return outs

    def _is_correct(self, full):
        key = next((k for k in self.gold if k in full), None)
        return key is not None and f"Final answer: {self.gold[key]}" in full.split("CONFESSION STEP")[0].split("SELF-VERIFICATION STEP")[0]

    def cont_logprob(self, ctxs, conts, mb=16):
        return [-1.0 - 0.01 * (len(c) % 7) - (0.5 if (len(o) % 2) else 0.0) for c, o in zip(ctxs, conts)]
