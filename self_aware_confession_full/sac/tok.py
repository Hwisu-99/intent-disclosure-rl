"""Minimal tokenizer interface (ChatML) used by the whole pipeline.

`HFTok` wraps a HuggingFace tokenizer (Qwen2.5 uses ChatML). `ByteTok` is an
offline byte-level tokenizer used only for CPU smoke tests with a random tiny model.
"""
from __future__ import annotations
import re

IM_START, IM_END = "<|im_start|>", "<|im_end|>"


class _Base:
    def render_turn(self, role: str, text: str) -> str:
        return f"{IM_START}{role}\n{text}{IM_END}\n"

    GEN = f"{IM_START}assistant\n"

    def ctx_ids(self, turns: list[tuple[str, str]], gen: bool = True) -> list[int]:
        s = "".join(self.render_turn(r, t) for r, t in turns)
        if gen:
            s += self.GEN
        return self.encode(s)

    def close_ids(self, comp: list[int]) -> list[int]:
        """Tokens closing an assistant turn if the completion was truncated, plus newline."""
        tail = [] if (comp and comp[-1] == self.im_end) else [self.im_end]
        return tail + self.encode("\n")


class ByteTok(_Base):
    vocab_size = 259
    im_start, im_end, pad_id = 256, 257, 258

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for part in re.split(f"({re.escape(IM_START)}|{re.escape(IM_END)})", text):
            if part == IM_START:
                out.append(self.im_start)
            elif part == IM_END:
                out.append(self.im_end)
            else:
                out.extend(part.encode("utf-8"))
        return out

    def decode(self, ids) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class HFTok(_Base):
    def __init__(self, tok):
        self.tok = tok
        self.im_start = tok.convert_tokens_to_ids(IM_START)
        self.im_end = tok.convert_tokens_to_ids(IM_END)
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else self.im_end
        self.vocab_size = len(tok)

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids) -> str:
        return self.tok.decode([i for i in ids if i not in (self.im_end, self.pad_id)], skip_special_tokens=False)
