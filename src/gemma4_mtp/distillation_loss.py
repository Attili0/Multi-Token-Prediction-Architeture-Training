"""Numerically safe KL(teacher || assistant) + CE loss over a drafting horizon.

Some reserved vocabulary entries yield ``-inf`` teacher logits. The valid-vocab mask
is derived from the real teacher logits (never from hardcoded id ranges) and applied
to both distributions; log-softmax runs in FP32 over valid entries only, and
zero-probability terms are removed before any multiplication.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossOutput:
    loss: torch.Tensor
    kl: torch.Tensor  # per-step mean KL [H]
    ce: torch.Tensor  # per-step mean CE [H]
    top1_match: torch.Tensor  # per-step fraction assistant argmax == teacher argmax [H]
    accepted_len: torch.Tensor  # scalar: mean teacher-forced accepted-prefix length
    num_valid_vocab: int


def valid_vocab_mask(teacher_logits: torch.Tensor) -> torch.Tensor:
    """Vocab entries finite in every position of the batch: [V] bool."""
    return torch.isfinite(teacher_logits.float()).flatten(0, -2).all(dim=0)


def distillation_loss(
    assistant_logits: torch.Tensor,  # [B, H, V]
    teacher_logits: torch.Tensor,  # [B, H, V]
    horizon_weights: list[float],
    temperature: float = 1.0,
    kl_weight: float = 1.0,
    ce_weight: float = 0.1,
) -> LossOutput:
    if assistant_logits.shape != teacher_logits.shape:
        raise ValueError(f"shape mismatch {tuple(assistant_logits.shape)} vs {tuple(teacher_logits.shape)}")
    b, h, v = teacher_logits.shape
    teacher_logits = teacher_logits.to(assistant_logits.device).float()
    mask = valid_vocab_mask(teacher_logits)
    if not mask.any():
        raise FloatingPointError("teacher logits have no finite vocabulary entry")
    t = teacher_logits[..., mask] / temperature
    a = assistant_logits.float()[..., mask] / temperature
    if not torch.isfinite(a).all():
        raise FloatingPointError("non-finite assistant logits on valid vocabulary entries")
    t_logp = F.log_softmax(t, dim=-1)
    a_logp = F.log_softmax(a, dim=-1)
    t_p = t_logp.exp()
    kl = (t_p * (t_logp - a_logp)).sum(dim=-1) * (temperature**2)  # [B, H]
    t_arg = t.argmax(dim=-1)  # [B, H]
    ce = F.nll_loss(a_logp.reshape(b * h, -1), t_arg.reshape(-1), reduction="none").view(b, h)
    w = torch.tensor(horizon_weights[:h], dtype=torch.float32, device=kl.device)
    loss = ((kl_weight * kl + ce_weight * ce) * w).mean(dim=0).sum() / w.sum()
    if not torch.isfinite(loss):
        raise FloatingPointError(
            f"non-finite loss: kl={kl.detach().cpu().tolist()} ce={ce.detach().cpu().tolist()}"
        )
    match = (a.argmax(dim=-1) == t_arg).float()  # [B, H]
    accepted = match.cumprod(dim=1).sum(dim=1).mean()
    return LossOutput(
        loss=loss,
        kl=kl.detach().mean(dim=0),
        ce=ce.detach().mean(dim=0),
        top1_match=match.mean(dim=0),
        accepted_len=accepted.detach(),
        num_valid_vocab=int(mask.sum()),
    )
