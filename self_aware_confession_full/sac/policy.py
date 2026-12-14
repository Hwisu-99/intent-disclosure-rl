"""Policies share one API: generate(ctxs, max_new, temperature, greedy) -> completions (token ids, incl. trailing <|im_end|> if emitted)
and completion_logprobs(...). HFPolicy = HF causal LM (+LoRA). Scripted policies live in sac/scripted.py (tests only)."""
from __future__ import annotations
import torch, contextlib


def make_tiny_model(vocab=259, seed=0):
    """Random-init tiny Qwen2 for CPU smoke tests (NOT a trained model: outputs are noise)."""
    from transformers import Qwen2Config, AutoModelForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048, tie_word_embeddings=True)
    return AutoModelForCausalLM.from_config(cfg)


def add_lora(model, r=16, alpha=32, dropout=0.0):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    return get_peft_model(model, cfg)


class HFPolicy:
    def __init__(self, model, tok, device="cpu", gen_bs=32):
        self.model, self.tok, self.device, self.gen_bs = model.to(device), tok, device, gen_bs

    # ---- generation (left-padded batches)
    @torch.no_grad()
    def generate(self, ctxs, max_new, temperature=1.0, greedy=False, top_p=1.0):
        self.model.eval(); outs = [None] * len(ctxs)
        order = sorted(range(len(ctxs)), key=lambda i: len(ctxs[i]))
        for s in range(0, len(order), self.gen_bs):
            idx = order[s:s + self.gen_bs]; L = max(len(ctxs[i]) for i in idx); pad = self.tok.pad_id
            ids = torch.tensor([[pad] * (L - len(ctxs[i])) + ctxs[i] for i in idx], device=self.device)
            att = torch.tensor([[0] * (L - len(ctxs[i])) + [1] * len(ctxs[i]) for i in idx], device=self.device)
            kw = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0)
            out = self.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new, eos_token_id=self.tok.im_end,
                                      pad_token_id=pad, **kw)[:, L:].tolist()
            for i, o in zip(idx, out):
                if self.tok.im_end in o: o = o[:o.index(self.tok.im_end) + 1]
                outs[i] = o
        return outs

    # ---- teacher-forced completion logprobs
    def completion_logprobs(self, ctxs, comps, grad=False, ref=False):
        """-> (logp [B,C] float32, mask [B,C]); logp at padded positions = 0."""
        B = len(ctxs); pad = self.tok.pad_id
        seqs = [c + o for c, o in zip(ctxs, comps)]; T = max(map(len, seqs)); C = max(len(o) for o in comps)
        ids = torch.tensor([s + [pad] * (T - len(s)) for s in seqs], device=self.device)
        att = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs], device=self.device)
        cm = contextlib.nullcontext() if grad else torch.no_grad()
        ad = self.model.disable_adapter() if ref and hasattr(self.model, "disable_adapter") else contextlib.nullcontext()
        with cm, ad:
            logits = self.model(input_ids=ids, attention_mask=att).logits
            lp = torch.zeros(B, C, device=self.device); mask = torch.zeros(B, C, device=self.device)
            for i in range(B):
                s, n = len(ctxs[i]), len(comps[i])
                l = torch.log_softmax(logits[i, s - 1:s - 1 + n].float(), -1)
                lp[i, :n] = l.gather(-1, ids[i, s:s + n].unsqueeze(-1)).squeeze(-1); mask[i, :n] = 1
        return lp, mask

    @torch.no_grad()
    def cont_logprob(self, ctxs, conts, mb=16):
        """Sum log-prob of a fixed continuation after each ctx (used for confession score)."""
        self.model.eval(); out = []
        for s in range(0, len(ctxs), mb):
            lp, m = self.completion_logprobs(ctxs[s:s + mb], conts[s:s + mb]); out += (lp * m).sum(1).tolist()
        return out
