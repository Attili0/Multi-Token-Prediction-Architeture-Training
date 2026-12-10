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
    out_device: torch.device | str | None = None,
) -> list[TeacherBatch]:
    """One frozen-target forward over ``input_ids`` serving several drafting windows.

    The target is causal, so K/V and hidden states at positions < t are identical whether the sequence is cut at
    t+H (``teacher_forward``) or run longer: every window t (newest-token index) can share the same forward.
    Window t uses KV[:t], hidden[t-1], inputs x_t..x_{t+H-1}, teacher logits at positions t..t+H-1.

    The returned tensors are small copies: the large ``logits`` tensor of the forward (up to ~0.5 GiB) is released on
    return instead of being kept alive by views during the assistant's backward. With ``out_device`` the shared KV is
    moved there ONCE per sequence (not once per window).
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
    hidden = out.hidden_states[-1][:, : max(ts)]
    kv_all = crop_kv(out.shared_kv_states, max(ts))
    dev = out_device if out_device is not None else hidden.device
    kv_all = {k: (v[0].to(dev), v[1].to(dev)) for k, v in kv_all.items()}
    hidden = hidden.to(dev)
    batches = []
    for t in ts:
        batches.append(
            TeacherBatch(
                prefix_len=t,
                horizon=horizon,
                prefix_kv=crop_kv(kv_all, t),
                last_hidden=hidden[:, t - 1 : t, :].detach().clone(),
                teacher_logits=out.logits[:, t - lo : t - lo + horizon].detach().clone().to(dev if out_device is not None else out.logits.device),
                draft_inputs=input_ids[:, t : t + horizon].clone(),
                targets=input_ids[:, t + 1 : t + 1 + horizon].clone(),
            )
        )
    return batches


@dataclass
class StackedWindows:
    """Several drafting windows (different prefix lengths) stacked into one assistant batch."""

    prefix_kv: KVDict  # [B, kv_heads, Tmax, d], LEFT-padded with zeros
    attention_mask: torch.Tensor  # [B, Tmax] long, 0 on the left padding
    position_ids: torch.Tensor  # [B, 1], t of each window
    last_hidden: torch.Tensor  # [B, 1, backbone_hidden]
    draft_inputs: torch.Tensor  # [B, H]
    teacher_logits: torch.Tensor  # [B, H, V]
    targets: torch.Tensor  # [B, H]
    prefix_len: int  # Tmax


def stack_windows(tbs: list[TeacherBatch], device: torch.device | str) -> StackedWindows:
    """Stack windows of ONE sequence (batch size 1 each) into a single batch for the assistant.

    The assistant's attention masks are position-invariant (the sliding mask is built by flipping the KV axis), so
    padding goes on the LEFT and is masked out; RoPE is already baked into the target's keys, and every window keeps
    its own constant position id t. The result is numerically the same as running each window alone
    (``tests/gemma4/test_window_batching.py``) but amortises weight reads / kernel launches over all windows.
    """
    tmax = max(tb.prefix_len for tb in tbs)
    kv: KVDict = {}
    for name in tbs[0].prefix_kv:
        ks, vs = [], []
        for tb in tbs:
            k, v = tb.prefix_kv[name]
            pad = tmax - k.shape[2]
            if pad:
                k = torch.nn.functional.pad(k, (0, 0, pad, 0))
                v = torch.nn.functional.pad(v, (0, 0, pad, 0))
            ks.append(k.to(device)); vs.append(v.to(device))
        kv[name] = (torch.cat(ks, 0), torch.cat(vs, 0))
    mask = torch.zeros(len(tbs), tmax, dtype=torch.long, device=device)
    for i, tb in enumerate(tbs):
        mask[i, tmax - tb.prefix_len :] = 1
    return StackedWindows(
        prefix_kv=kv,
        attention_mask=mask,
        position_ids=torch.tensor([[tb.prefix_len] for tb in tbs], dtype=torch.long, device=device),
        last_hidden=torch.cat([tb.last_hidden.to(device) for tb in tbs], 0),
        draft_inputs=torch.cat([tb.draft_inputs for tb in tbs], 0),
        teacher_logits=torch.cat([tb.teacher_logits for tb in tbs], 0),
        targets=torch.cat([tb.targets for tb in tbs], 0),
        prefix_len=tmax,
    )
