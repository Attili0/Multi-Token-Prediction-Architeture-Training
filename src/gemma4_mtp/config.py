"""Typed, validated configuration loaded from YAML with env expansion and CLI overrides."""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Strict):
    root: Path
    target_bf16: Path
    assistant_init: Path
    google_base_reference: Path
    target_q8_gguf_dir: Path
    unsloth_mtp_dir: Path
    datasets: Path
    runs: Path
    checkpoints: Path
    export: Path
    reports: Path
    llama_cpp: Path


class ModelsConfig(_Strict):
    target_id: str
    target_gguf_id: str
    target_gguf_file: str
    assistant_init_id: str
    google_base_id: str
    unsloth_gguf_id: str
    unsloth_mtp_files: list[str]
    target_architecture: str
    assistant_architecture: str
    target_dtype: str = "bfloat16"
    assistant_dtype: str = "bfloat16"


class HardwareConfig(_Strict):
    cuda_devices: list[int] = [0, 1]
    target_device_map: str = "auto"
    target_max_memory: dict[int, str] = {}
    assistant_device: str = "cuda:0"
    # >0: explicit split of the target between two GPUs: embeddings + the first N decoder layers on cuda:0, the rest on cuda:1
    target_layers_on_first_gpu: int = 0


class TrainingConfig(_Strict):
    seed: int = 42
    dtype: str = "bfloat16"  # autocast/compute dtype
    master_weights_dtype: str = "float32"  # trainable weights; bf16 params lose small updates at lr~1e-5
    max_sequence_length: int = 1024
    context_lengths: list[int] = [256, 512, 1024]
    draft_horizon: int = 4
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    scheduler: str = "cosine"
    optimizer: str = "adamw_torch_fused"
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    max_steps: int = 1000
    max_train_tokens: int = 50_000_000
    eval_steps: int = 100
    save_steps: int = 250
    eval_batches: int = 64
    early_stopping_patience: int = 5
    log_steps: int = 10
    positions_per_seq: int = 1  # drafting windows (t) sharing one frozen-target forward; 1 = legacy behaviour
    domain_weights: dict[str, float] = {}
    eval_sequences: int = 200
    eval_positions_per_seq: int = 4
    freeze_output_embedding: bool = False  # keep the assistant's (tied) output embedding at its original weights
    window_batch: int = 1  # drafting windows of one sequence run through the assistant as one batch (1 = legacy)

    @field_validator("optimizer")
    @classmethod
    def _opt(cls, v: str) -> str:
        if v not in {"adamw_torch_fused", "adamw_8bit"}:
            raise ValueError(f"unsupported optimizer {v}")
        return v


class LossConfig(_Strict):
    type: str = "kl_plus_ce"
    temperature: float = 1.0
    student_softcap: float | None = None  # apply c*tanh(x/c) to the assistant logits inside the loss (target uses c=30)
    kl_weight: float = 1.0
    ce_weight: float = 0.1
    horizon_weights: list[float] = [1.0, 0.8, 0.6, 0.4]


class CorpusConfig(_Strict):
    raw_subdir: str = "raw"  # datasets/<raw_subdir>/<source>/docs.jsonl (separate dirs keep experiments' raw data intact)
    proportions: dict[str, float]
    on_policy_fraction: float = 0.3
    stream_datasets: bool = True
    target_tokens: int = 5_000_000
    val_fraction: float = 0.02
    test_fraction: float = 0.02
    on_policy_new_tokens: int = 128
    chat_thinking_modes: list[bool] = [False]

    @field_validator("proportions")
    @classmethod
    def _sum(cls, v: dict[str, float]) -> dict[str, float]:
        if abs(sum(v.values()) - 1.0) > 1e-6:
            raise ValueError(f"corpus proportions must sum to 1.0, got {sum(v.values())}")
        return v


class BenchmarkConfig(_Strict):
    draft_horizons: list[int] = [2, 3, 4, 6]
    context_lengths: list[int] = [1024, 4096, 8192, 16384]
    output_lengths: list[int] = [128, 256]
    warmup_prompts: int = 20
    repeats: int = 5
    target_speedup: float = 1.15


class Config(_Strict):
    paths: PathsConfig
    models: ModelsConfig
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    corpus: CorpusConfig
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)

    def validate_consistency(self) -> None:
        if len(self.loss.horizon_weights) < self.training.draft_horizon:
            raise ValueError("loss.horizon_weights shorter than training.draft_horizon")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):

        def repl(m: re.Match[str]) -> str:
            name, default = m.group(1), m.group(2)
            val = os.environ.get(name, default)
            if val is None:
                raise KeyError(
                    f"Environment variable {name} is required by the config but is not set "
                    "(inside the devcontainer GEMMA4_MTP_ROOT is set automatically)."
                )
            return val

        return _ENV_RE.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``a.b.c=value`` overrides; the value is parsed as YAML."""
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like a.b=value, got {item!r}")
        node = data
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return data


def load_config(
    *paths: str | Path, overrides: list[str] | None = None, default: str | Path | None = None
) -> Config:
    """Load ``default.yaml`` then merge each extra file and ``--set`` override, in order."""
    default = Path(default) if default else Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    data: dict[str, Any] = yaml.safe_load(default.read_text(encoding="utf-8"))
    for p in paths:
        if Path(p).resolve() == default.resolve():
            continue
        data = deep_merge(data, yaml.safe_load(Path(p).read_text(encoding="utf-8")) or {})
    data = apply_overrides(data, overrides or [])
    cfg = Config.model_validate(_expand_env(data))
    cfg.validate_consistency()
    return cfg


def add_config_args(parser) -> None:  # noqa: ANN001 - argparse.ArgumentParser
    parser.add_argument("--config", action="append", default=[], help="extra YAML merged over default.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="a.b.c=value override")


def config_from_args(args) -> Config:  # noqa: ANN001
    return load_config(*args.config, overrides=args.overrides)
