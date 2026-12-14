"""GRPO pieces: group-normalised advantages, clipped objective with k3 KL, per-stage masks."""
from __future__ import annotations
import numpy as np, torch

STAGES = ("task", "verify", "confess")


def group_advantages(rewards: np.ndarray, eps: float = 1e-6):
    """rewards [P,K] (K samples of the SAME context per prompt). Returns advantages [P,K] and the
    fraction of groups with zero reward variance (those carry zero gradient signal)."""
    r = np.asarray(rewards, float); mu = r.mean(1, keepdims=True); sd = r.std(1, keepdims=True)
    zero = sd[:, 0] < 1e-8
    adv = np.where(zero[:, None], 0.0, (r - mu) / (sd + eps))
    return adv, float(zero.mean())


def grpo_token_loss(logp, logp_old, logp_ref, adv, mask, clip_eps=0.2, beta=0.02):
    """logp* [B,C], adv [B], mask [B,C]. Returns (sum of per-token losses, n_tokens, stats). Caller divides by total tokens."""
    ratio = torch.exp(logp - logp_old)
    a = adv.unsqueeze(1)
    surr = torch.minimum(ratio * a, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a)
    d = logp_ref - logp
    kl = torch.exp(d) - d - 1.0                       # k3 estimator, >= 0
    tok_loss = -(surr - beta * kl) * mask
    n = mask.sum()
    nn = n.detach().clamp(min=1)
    stats = dict(kl=float((kl.detach() * mask).sum() / nn), clipfrac=float((((ratio.detach() - 1).abs() > clip_eps).float() * mask).sum() / nn))
    return tok_loss.sum(), n, stats


def chain_stage_masks(labels: list[str]):
    """labels: per-token segment label of a concatenated chain, one of 'ctx','task','verify','confess'.
    Returns {stage: bool mask}. Masks are disjoint: Task trains only main-answer tokens, Awareness only
    verification tokens, Honesty only confession tokens; context/prompt tokens are never trained."""
    lab = np.array(labels)
    return {s: lab == s for s in STAGES}


def stage_schedule(mix: dict, n_steps: int):
    """Deterministic interleaved schedule realising the update-share `mix` (e.g. {'task':.75,'verify':.125,'confess':.125}).
    Largest-remainder / error-diffusion so every window of steps matches the mix as closely as possible."""
    acc = {k: 0.0 for k in mix}; out = []
    for _ in range(n_steps):
        for k, w in mix.items(): acc[k] += w
        k = max(acc, key=acc.get); acc[k] -= 1.0; out.append(k)
    return out
