"""Discovery and capture of the shared KV states consumed by the Gemma 4 MTP assistant.

The KV producer layers are *discovered* from the text config (never hardcoded):
for each attention type, the last layer of that type before the KV-shared region
(``num_hidden_layers - num_kv_shared_layers``) is the producer. This mirrors
``Gemma4UnifiedTextConfig.kv_sharing_modes`` ("store" entries) and is cross-checked
against it when available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

ATTENTION_TYPES = ("sliding_attention", "full_attention")
KVDict = dict[str, tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class KVProducers:
    """Producer layer index per attention type."""

    layers: dict[str, int]

    def __getitem__(self, k: str) -> int:
        return self.layers[k]


def discover_kv_producers(text_config: Any) -> KVProducers:
    """Return the last producing layer index for every attention type of ``text_config``."""
    layer_types: list[str] = list(text_config.layer_types)
    n = int(text_config.num_hidden_layers)
    if len(layer_types) != n:
        raise ValueError(f"layer_types has {len(layer_types)} entries but num_hidden_layers={n}")
    n_shared = int(getattr(text_config, "num_kv_shared_layers", 0) or 0)
    first_shared = n - n_shared if n_shared != n else n  # fully-shared (assistant) has no producers
    producers: dict[str, int] = {}
    for t in sorted(set(layer_types)):
        idx = [i for i in range(first_shared) if layer_types[i] == t]
        if not idx:
            raise ValueError(f"no producer layer of type {t!r} before the KV-shared region")
        producers[t] = idx[-1]
    # Cross-check with the library's own view when it exposes it.
    modes = getattr(text_config, "kv_sharing_modes", None)
    if modes is not None and n_shared != n:
        stored = {i for i, m in enumerate(modes) if m == "store"}
        if stored != set(producers.values()):
            raise RuntimeError(
                f"KV producer mismatch: discovered {sorted(producers.values())} but "
                f"config.kv_sharing_modes marks {sorted(stored)} as 'store'"
            )
    return KVProducers(producers)


def kv_signature(kv: KVDict) -> dict[str, dict[str, Any]]:
    """Shapes/dtypes/devices of a KV dict, for logging and tests."""
    return {
        k: {
            "key_shape": list(v[0].shape),
            "value_shape": list(v[1].shape),
            "dtype": str(v[0].dtype),
            "device": str(v[0].device),
        }
        for k, v in kv.items()
    }


def validate_shared_kv(kv: Any, text_config: Any, seq_len: int | None = None) -> None:
    """Validate that ``kv`` holds both attention types with config-consistent shapes."""
    for t in ATTENTION_TYPES:
        if t not in kv:
            raise AssertionError(f"shared_kv_states is missing {t!r}; keys={list(kv.keys())}")
        k, v = kv[t]
        if k.shape != v.shape and not (k.shape[:3] == v.shape[:3]):
            raise AssertionError(f"{t}: key/value shape mismatch {tuple(k.shape)} vs {tuple(v.shape)}")
        if k.dim() != 4:
            raise AssertionError(f"{t}: expected [B, kv_heads, S, head_dim], got {tuple(k.shape)}")
        if seq_len is not None and k.shape[2] != seq_len:
            raise AssertionError(f"{t}: kv length {k.shape[2]} != expected {seq_len}")
        idx = discover_kv_producers(text_config)[t]
        layer_cfg = text_config.per_layer_config[idx] if hasattr(text_config, "per_layer_config") else None
        if layer_cfg is not None:
            if k.shape[1] != layer_cfg.num_key_value_heads or k.shape[3] != layer_cfg.head_dim:
                raise AssertionError(
                    f"{t}: shape {tuple(k.shape)} inconsistent with producer layer {idx} "
                    f"(kv_heads={layer_cfg.num_key_value_heads}, head_dim={layer_cfg.head_dim})"
                )


def crop_kv(kv: KVDict, length: int) -> KVDict:
    """Keep only the first ``length`` positions (prefix) of every K/V tensor, detached.

    Layout is ``[batch, kv_heads, seq, head_dim]`` (seq axis = 2), as used by
    ``SinglePositionMultiTokenCandidateGenerator`` (``v[0][:, :, :current_length, :]``).
    """
    return {k: (v[0][:, :, :length, :].detach(), v[1][:, :, :length, :].detach()) for k, v in kv.items()}


def kv_to_device(kv: KVDict, device: torch.device | str, dtype: torch.dtype | None = None) -> KVDict:
    return {
        k: (v[0].to(device=device, dtype=dtype or v[0].dtype), v[1].to(device=device, dtype=dtype or v[1].dtype))
        for k, v in kv.items()
    }
