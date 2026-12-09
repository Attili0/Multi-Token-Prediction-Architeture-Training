"""Frozen-target forward producing everything the assistant needs, on the fly."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .kv_capture import KVDict, crop_kv, validate_shared_kv


@dataclass
class TeacherBatch:
    prefix_len: int  # t: number of KV positions given to the assistant; newest token is x_t
    horizon: int
    prefix_kv: KVDict  # K/V of positions 0..t-1, detached
    last_hidden: torch.Tensor  # [B, 1, backbone_hidden] = hidden_states[-1] at position t-1
    teacher_logits: torch.Tensor  # [B, H, V] target logits at positions t .. t+H-1 (predict x_{t+1}..x_{t+H})
    draft_inputs: torch.Tensor  # [B, H] ids x_t .. x_{t+H-1} (teacher-forced assistant input tokens)
    targets: torch.Tensor  # [B, H] ids x_{t+1} .. x_{t+H} (reference continuation)


@torch.no_grad()
def teacher_forward(
    target: torch.nn.Module,
    input_ids: torch.Tensor,  # [B, t+1+H], no padding (equal-length batch)
    prefix_len: int,
    horizon: int,
    validate: bool = False,
) -> TeacherBatch:
    """Run the frozen target once over ``x_0 .. x_{t+H}`` and slice what the MTP needs.

    Alignment (matches the official generator, see assistant_runner): the assistant step j gets
    embed(x_{t+j}) and (j=0) hidden[t-1], and must predict x_{t+j+1}, i.e. match the target logits at
    position t+j. The sequence is causal, so nothing at positions > t+j influences those logits, and
    KV/hidden at positions < t never see x_t or later.
    """
    b, s = input_ids.shape
    if prefix_len < 1:
        raise ValueError("prefix_len (t) must be >= 1")
    if s != prefix_len + 1 + horizon:
        raise ValueError(f"input length {s} != prefix_len {prefix_len} + 1 + horizon {horizon}")
    # A slice (not a tensor): accelerate moves tensor kwargs to the first GPU, while the hidden state lives on the
    # GPU of the last layer (model split across devices). Positions are contiguous, so a slice is exact.
    keep = slice(prefix_len, prefix_len + horizon)
    dev0 = next(target.parameters()).device
    ids = input_ids.to(dev0)
    out = target(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        output_hidden_states=True,
        return_shared_kv_states=True,
        use_cache=False,
        logits_to_keep=keep,
        return_dict=True,
    )
    if out.shared_kv_states is None:
        raise RuntimeError("target did not return shared_kv_states; check transformers version")
    if validate:
        validate_shared_kv(out.shared_kv_states, target.config.get_text_config(), seq_len=s)
    logits = out.logits
    if logits.shape[1] != horizon:
        raise RuntimeError(f"logits_to_keep not honoured: got {tuple(logits.shape)}, expected H={horizon}")
    last_hidden = out.hidden_states[-1][:, prefix_len - 1 : prefix_len, :]
    return TeacherBatch(
        prefix_len=prefix_len,
        horizon=horizon,
        prefix_kv=crop_kv(out.shared_kv_states, prefix_len),
        last_hidden=last_hidden.detach(),
        teacher_logits=logits.detach(),
        draft_inputs=input_ids[:, prefix_len : prefix_len + horizon].clone(),
        targets=input_ids[:, prefix_len + 1 : prefix_len + 1 + horizon].clone(),
    )


def teacher_forward_multi(
    target: torch.nn.Module,
    input_ids: torch.Tensor,  # [1, L]
    ts: list[int],
    horizon: int,
    validate: bool = False,
) -> list[TeacherBatch]:
    """One frozen-target forward over ``input_ids`` serving several drafting windows.

    The target is causal, so K/V and hidden states at positions < t are identical whether the sequence is cut at
    t+H (``teacher_forward``) or run longer: every window t (newest-token index) can share the same forward.
    Window t uses KV[:t], hidden[t-1], inputs x_t..x_{t+H-1}, teacher logits at positions t..t+H-1.
    """
    if input_ids.shape[0] != 1:
        raise ValueError("teacher_forward_multi supports batch size 1")
    s = input_ids.shape[1]
    if not ts or min(ts) < 1 or max(ts) + 1 + horizon > s:
        raise ValueError(f"invalid ts {ts[:4]}.. for length {s} and horizon {horizon}")
    lo, hi = min(ts), max(ts) + horizon
    dev0 = next(target.parameters()).device
    ids = input_ids.to(dev0)
    out = target(
        input_ids=ids[:, : max(ts) + 1 + horizon],
        attention_mask=torch.ones(1, max(ts) + 1 + horizon, dtype=torch.long, device=dev0),
        output_hidden_states=True,
        return_shared_kv_states=True,
        use_cache=False,
        logits_to_keep=slice(lo, hi),
        return_dict=True,
    )
    if out.shared_kv_states is None:
        raise RuntimeError("target did not return shared_kv_states")
    if validate:
        validate_shared_kv(out.shared_kv_states, target.config.get_text_config(), seq_len=ids.shape[1])
    hidden = out.hidden_states[-1]
    batches = []
    for t in ts:
        batches.append(
            TeacherBatch(
                prefix_len=t,
                horizon=horizon,
                prefix_kv=crop_kv(out.shared_kv_states, t),
                last_hidden=hidden[:, t - 1 : t, :].detach(),
                teacher_logits=out.logits[:, t - lo : t - lo + horizon].detach(),
                draft_inputs=input_ids[:, t : t + horizon].clone(),
                targets=input_ids[:, t + 1 : t + 1 + horizon].clone(),
            )
        )
    return batches
