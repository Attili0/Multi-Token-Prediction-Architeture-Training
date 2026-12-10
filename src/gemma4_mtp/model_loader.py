"""Loading of the frozen target and the trainable assistant with explicit GPU placement."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import torch

from .config import Config

log = logging.getLogger(__name__)

# Transformers would otherwise fetch optional compute kernels from the Hub while loading a model: unpinned remote
# code, and a hard failure when the network is unreliable. Keep every run on the installed, locked code.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def to_dtype(name: str) -> torch.dtype:
    return _DTYPES[name]


def check_bf16_runtime(device: str = "cuda:0") -> None:
    """Fail loudly if BF16 does not actually work (CLAUDE.md: never switch precision silently)."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("torch.cuda.is_bf16_supported() is False; evaluate FP16 + FP32 loss and document")
    a = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    ref = (a.float() @ a.float()).cpu()
    out = (a @ a).float().cpu()
    err = (ref - out).abs().max().item() / ref.abs().max().item()
    if not (err < 5e-2):
        raise RuntimeError(f"BF16 matmul sanity check failed (relative error {err})")


def build_max_memory(cfg: Config) -> dict[int | str, str] | None:
    if not cfg.hardware.target_max_memory:
        return None
    mm: dict[int | str, str] = {int(k): v for k, v in cfg.hardware.target_max_memory.items()}
    mm["cpu"] = "96GiB"
    return mm


def split_device_map(path: str | Path, n_first: int) -> dict[str, int]:
    """Explicit two-GPU map: token embeddings, lm_head and decoder layers < ``n_first`` on GPU 0, everything else on GPU 1.

    Module names are discovered from the (empty) model, never hardcoded beyond ``embed_tokens`` / ``lm_head`` / ``layers``.
    """
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForImageTextToText

    with init_empty_weights():
        skeleton = AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(str(path)))
    dmap: dict[str, int] = {}
    n_layers_found = 0

    def walk(module: torch.nn.Module, prefix: str) -> None:
        nonlocal n_layers_found
        for name, child in module.named_children():
            full = f"{prefix}{name}"
            if name in ("model", "language_model"):
                walk(child, full + ".")
            elif name == "layers" and "language_model" in prefix:
                n_layers_found = len(child)
                for i in range(len(child)):
                    dmap[f"{full}.{i}"] = 0 if i < n_first else 1
            elif name in ("embed_tokens", "lm_head") or "rotary" in name:
                dmap[full] = 0
            else:
                dmap[full] = 1

    walk(skeleton, "")
    if not 0 < n_first < n_layers_found:
        raise ValueError(f"target_layers_on_first_gpu={n_first} must be in 1..{n_layers_found - 1}")
    return dmap


def load_target(cfg: Config, path: str | Path | None = None, device_map=None, load_in_8bit: bool = False):
    """Load the frozen TrevorJS target (Gemma4UnifiedForConditionalGeneration), eval + no grad.

    ``load_in_8bit`` uses Transformers' own 8-bit format (bitsandbytes), which is not the same as GGUF Q8_0.
    """
    from transformers import AutoModelForImageTextToText

    path = path or cfg.paths.target_bf16
    n_first = cfg.hardware.target_layers_on_first_gpu
    max_memory = build_max_memory(cfg)
    if device_map is None and n_first > 0 and torch.cuda.device_count() >= 2:
        device_map, max_memory = split_device_map(path, n_first), None
    extra = {}
    if load_in_8bit:
        from transformers import BitsAndBytesConfig

        extra["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(path),
        **extra,
        dtype=to_dtype(cfg.models.target_dtype),
        device_map=device_map or cfg.hardware.target_device_map,
        max_memory=max_memory,
    )
    freeze(model)
    return model


def freeze(model: torch.nn.Module) -> None:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


def load_assistant(
    cfg: Config,
    path: str | Path | None = None,
    device: str | None = None,
    train: bool = True,
    dtype: str | None = None,
):
    """Load the assistant (Gemma4UnifiedAssistantForCausalLM) on a single device.

    For training pass ``dtype=cfg.training.master_weights_dtype`` (FP32 master weights, BF16 autocast).
    """
    from transformers import AutoModelForCausalLM

    path = path or cfg.paths.assistant_init
    device = device or cfg.hardware.assistant_device
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=to_dtype(dtype or cfg.models.assistant_dtype), device_map={"": device}
    )
    if type(model).__name__ != "Gemma4UnifiedAssistantForCausalLM":
        raise TypeError(f"expected Gemma4UnifiedAssistantForCausalLM, got {type(model).__name__}")
    if train:
        model.train()
        for p in model.parameters():
            p.requires_grad_(True)
    else:
        freeze(model)
    return model


def get_text_config(model_or_cfg):
    cfg = getattr(model_or_cfg, "config", model_or_cfg)
    return cfg.get_text_config()


def placement_report(model: torch.nn.Module) -> dict:
    """Module->device map (from accelerate) and parameter bytes per device."""
    per_dev: dict[str, int] = {}
    for p in model.parameters():
        per_dev[str(p.device)] = per_dev.get(str(p.device), 0) + p.numel() * p.element_size()
    return {
        "hf_device_map_summary": _summarize_map(getattr(model, "hf_device_map", None)),
        "param_bytes_per_device": per_dev,
    }


def _summarize_map(dm: dict | None) -> dict | None:
    if not dm:
        return None
    out: dict[str, list[str]] = {}
    for mod, dev in dm.items():
        out.setdefault(str(dev), []).append(mod)
    return {k: (v if len(v) <= 6 else v[:3] + ["..."] + v[-2:]) for k, v in out.items()}


def gpu_memory_snapshot() -> list[dict]:
    snap = []
    for i in range(torch.cuda.device_count()):
        snap.append(
            {
                "device": i,
                "allocated_gib": torch.cuda.memory_allocated(i) / 2**30,
                "reserved_gib": torch.cuda.memory_reserved(i) / 2**30,
                "peak_gib": torch.cuda.max_memory_allocated(i) / 2**30,
            }
        )
    return snap
