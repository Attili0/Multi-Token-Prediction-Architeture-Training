"""Assistant (MTP) drafting that mirrors ``SinglePositionMultiTokenCandidateGenerator``.

Verified contract (measured against transformers 5.27.0, see docs/gemma4/PROGRESS.md): with ``t`` = index of the
newest sampled token x_t, the first draft call receives embed(x_t), the target final hidden of position
t-1 (the state that produced x_t), KV of positions 0..t-1 (length t) and ``position_ids = [[t]]``.

Two entry points:
* :func:`draft_one_step` - exact single call as done by the official generator.
* :func:`rollout` - teacher-forced multi-step unroll used for training; the hidden
  state fed to step j>0 is the assistant's *own projected* output (never a teacher hidden).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .kv_capture import KVDict


@dataclass
class DraftStep:
    logits: torch.Tensor  # [B, 1, V] (assistant device -> source device as in the official forward)
    projected_hidden: torch.Tensor  # [B, 1, backbone_hidden] (post_projection output)


def prefix_position_ids(batch: int, prefix_len: int, device: torch.device | str) -> torch.LongTensor:
    """Constant position id = ``prefix_len`` (= index of the newest token x_t; KV has ``prefix_len`` entries)."""
    return torch.full((batch, 1), prefix_len, dtype=torch.long, device=device)


def draft_one_step(
    assistant: nn.Module,
    embed_fn: nn.Module,
    last_token_id: torch.Tensor,  # [B, 1]
    last_hidden_state: torch.Tensor,  # [B, 1, backbone_hidden]
    shared_kv_states: KVDict,
    attention_mask: torch.Tensor | None,  # [B, prefix_len]
    position_ids: torch.Tensor,  # [B, 1]
) -> DraftStep:
    """One assistant call, argument-for-argument identical to the official generator."""
    last_token_embedding = embed_fn(last_token_id)
    inputs_embeds = torch.cat([last_token_embedding.to(last_hidden_state.device), last_hidden_state], dim=-1)
    out = assistant(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        shared_kv_states=shared_kv_states,
        use_cache=False,
    )
    return DraftStep(logits=out.logits, projected_hidden=out.last_hidden_state)


def rollout(
    assistant: nn.Module,
    embed_fn: nn.Module,
    token_ids: torch.Tensor,  # [B, H] teacher-forced input tokens x_t .. x_{t+H-1}
    init_hidden: torch.Tensor,  # [B, 1, backbone_hidden] teacher final hidden at position t-1
    prefix_kv: KVDict,
    prefix_len: int,
    horizon: int,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher-forced unroll. Returns logits [B, H, V] and the projected hiddens [B, H, D].

    Step 0 consumes the teacher hidden; steps j>0 consume the assistant's previous
    projected hidden (exactly the feedback used during real drafting).
    """
    b = token_ids.shape[0]
    device = init_hidden.device
    if attention_mask is None:
        attention_mask = torch.ones(b, prefix_len, dtype=torch.long, device=device)
    pos = position_ids if position_ids is not None else prefix_position_ids(b, prefix_len, device)
    hidden = init_hidden
    logits, hiddens = [], []
    for j in range(horizon):
        step = draft_one_step(
            assistant, embed_fn, token_ids[:, j : j + 1], hidden, prefix_kv, attention_mask, pos
        )
        logits.append(step.logits)
        hiddens.append(step.projected_hidden)
        hidden = step.projected_hidden.to(device)  # feedback: assistant's own projection
    return torch.cat(logits, dim=1), torch.cat(hiddens, dim=1)


@torch.no_grad()
def greedy_draft(
    assistant: nn.Module,
    embed_fn: nn.Module,
    last_token_id: torch.Tensor,
    last_hidden_state: torch.Tensor,
    shared_kv_states: KVDict,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Autoregressive greedy drafting (the official loop, ``argmax`` on assistant logits)."""
    toks, lgs = [], []
    tok, hid = last_token_id, last_hidden_state
    for _ in range(num_tokens):
        s = draft_one_step(assistant, embed_fn, tok, hid, shared_kv_states, attention_mask, position_ids)
        tok = s.logits.argmax(dim=-1)
        hid = s.projected_hidden
        toks.append(tok)
        lgs.append(s.logits)
    return torch.cat(toks, dim=1), torch.cat(lgs, dim=1)
