"""Static audit of the downloaded target/assistant checkpoints (configs + safetensors headers).

Needs no GPU and does not load weights: tensor names/shapes come from safetensors headers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .kv_capture import discover_kv_producers


def read_config(path: str | Path) -> dict[str, Any]:
    return json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))


def safetensors_header(path: str | Path) -> dict[str, dict]:
    """Merge the JSON headers of every *.safetensors in a directory (name -> {dtype, shape})."""
    import struct

    out: dict[str, dict] = {}
    for f in sorted(Path(path).glob("*.safetensors")):
        with open(f, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k != "__metadata__":
                out[k] = {"dtype": v["dtype"], "shape": v["shape"]}
    return out


class _TC:
    """Minimal text-config view so discover_kv_producers works on raw JSON."""

    def __init__(self, d: dict[str, Any]) -> None:
        self.layer_types = d["layer_types"]
        self.num_hidden_layers = d["num_hidden_layers"]
        self.num_kv_shared_layers = d.get("num_kv_shared_layers", 0) or 0


def audit(target_dir: str | Path, assistant_dir: str | Path) -> dict[str, Any]:
    t, a = read_config(target_dir), read_config(assistant_dir)
    tt, at = t["text_config"], a["text_config"]
    errors: list[str] = []
    tprod = discover_kv_producers(_TC(tt)).layers
    # The assistant's own layer_types describe its 4 layers; it consumes all of them from the target.
    aheader = safetensors_header(assistant_dir)

    def shape(name_part: str) -> list[int] | None:
        for k, v in aheader.items():
            if k.endswith(name_part):
                return v["shape"]
        return None

    pre, post = shape("pre_projection.weight"), shape("post_projection.weight")
    rep: dict[str, Any] = {
        "target": {
            "model_type": t["model_type"],
            "hidden_size": tt["hidden_size"],
            "num_hidden_layers": tt["num_hidden_layers"],
            "num_kv_shared_layers": tt.get("num_kv_shared_layers", 0),
            "layer_type_counts": {k: tt["layer_types"].count(k) for k in sorted(set(tt["layer_types"]))},
            "kv_producer_layers": tprod,
            "num_key_value_heads": tt["num_key_value_heads"],
            "num_global_key_value_heads": tt.get("num_global_key_value_heads"),
            "head_dim": tt["head_dim"],
            "global_head_dim": tt.get("global_head_dim"),
            "sliding_window": tt["sliding_window"],
            "attention_k_eq_v": tt.get("attention_k_eq_v"),
            "vocab_size": tt["vocab_size"],
            "final_logit_softcapping": tt.get("final_logit_softcapping"),
            "tie_word_embeddings": t.get("tie_word_embeddings"),
        },
        "assistant": {
            "model_type": a["model_type"],
            "backbone_hidden_size": a["backbone_hidden_size"],
            "hidden_size": at["hidden_size"],
            "num_hidden_layers": at["num_hidden_layers"],
            "layer_types": at["layer_types"],
            "num_kv_shared_layers": at.get("num_kv_shared_layers"),
            "use_ordered_embeddings": a.get("use_ordered_embeddings"),
            "tie_word_embeddings": a.get("tie_word_embeddings"),
            "vocab_size": at["vocab_size"],
            "pre_projection_shape": pre,
            "post_projection_shape": post,
            "num_tensors": len(aheader),
            "has_masked_embedding_tensors": any("masked_embedding" in k or "centroids" in k for k in aheader),
        },
    }
    if t["model_type"] != "gemma4_unified":
        errors.append(f"target model_type {t['model_type']} != gemma4_unified")
    if a["model_type"] != "gemma4_unified_assistant":
        errors.append(f"assistant model_type {a['model_type']} != gemma4_unified_assistant")
    if a["backbone_hidden_size"] != tt["hidden_size"]:
        errors.append("assistant.backbone_hidden_size != target hidden_size")
    if at["vocab_size"] != tt["vocab_size"]:
        errors.append("vocab size mismatch between target and assistant")
    if pre != [at["hidden_size"], 2 * a["backbone_hidden_size"]]:
        errors.append(f"pre_projection shape {pre} unexpected")
    if post != [a["backbone_hidden_size"], at["hidden_size"]]:
        errors.append(f"post_projection shape {post} unexpected")
    if a.get("use_ordered_embeddings") and not rep["assistant"]["has_masked_embedding_tensors"]:
        errors.append("use_ordered_embeddings=true but centroid tensors are missing")
    if not a.get("use_ordered_embeddings") and rep["assistant"]["has_masked_embedding_tensors"]:
        errors.append("centroid tensors present but use_ordered_embeddings=false")
    if set(tprod) != {"sliding_attention", "full_attention"}:
        errors.append(f"unexpected KV producer types {sorted(tprod)}")
    rep["errors"] = errors
    rep["ok"] = not errors
    return rep
