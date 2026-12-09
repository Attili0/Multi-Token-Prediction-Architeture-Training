"""Atomic training checkpoints with exact resume (model, optimizer, scheduler, RNG, step)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from .io_utils import atomic_dir, read_json, write_json_atomic


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    out_dir: str | Path, step: int, assistant, optimizer, scheduler, meta: dict, config_resolved: dict
) -> Path:
    final = Path(out_dir) / f"step-{step:07d}"
    with atomic_dir(final) as tmp:
        assistant.save_pretrained(tmp / "assistant", safe_serialization=True)
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": rng_state(),
                "step": step,
                "meta": meta,
            },
            tmp / "trainer_state.pt",
        )
        write_json_atomic(tmp / "config_resolved.json", config_resolved)
        write_json_atomic(tmp / "meta.json", {"step": step, **meta})
    return final


def latest_checkpoint(out_dir: str | Path) -> Path | None:
    d = Path(out_dir)
    if not d.exists():
        return None
    cks = sorted(p for p in d.glob("step-*") if p.is_dir() and not p.name.endswith(".tmp"))
    return cks[-1] if cks else None


def load_trainer_state(ckpt: str | Path, optimizer, scheduler) -> dict:
    # trainer_state.pt holds our own RNG tuples/numpy arrays: weights_only=False is intended
    # for checkpoints this project wrote itself. Never load third-party trainer_state files.
    st = torch.load(Path(ckpt) / "trainer_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(st["optimizer"])
    scheduler.load_state_dict(st["scheduler"])
    set_rng_state(st["rng"])
    return {"step": st["step"], "meta": st["meta"], **read_json(Path(ckpt) / "meta.json")}
