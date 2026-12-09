"""Loading of the frozen target and the trainable assistant with explicit GPU placement."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from .config import Config

log = logging.getLogger(__name__)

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


def load_target(cfg: Config, path: str | Path | None = None, device_map=None):
    """Load the frozen TrevorJS target (Gemma4UnifiedForConditionalGeneration), eval + no grad."""
    from transformers import AutoModelForImageTextToText

    path = path or cfg.paths.target_bf16
    model = AutoModelForImageTextToText.from_pretrained(
        str(path),
        dtype=to_dtype(cfg.models.target_dtype),
        device_map=device_map or cfg.hardware.target_device_map,
        max_memory=build_max_memory(cfg),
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
