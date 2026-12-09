"""Record library versions, upstream commit info, GPUs and a BF16 runtime test."""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="reports/environment.json")
    args = ap.parse_args()
    info: dict = {"python": sys.version, "platform": platform.platform(), "packages": {}}
    for pkg in ("torch", "transformers", "accelerate", "huggingface_hub", "datasets", "safetensors", "tokenizers",
                "gguf", "numpy", "pydantic", "pyyaml", "sentencepiece", "bitsandbytes", "pytest"):
        try:
            info["packages"][pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            info["packages"][pkg] = None
    try:
        import torch

        info["cuda"] = {"torch_cuda": torch.version.cuda, "available": torch.cuda.is_available(),
                        "device_count": torch.cuda.device_count()}
        if torch.cuda.is_available():
            info["cuda"]["devices"] = [
                {"index": i, "name": torch.cuda.get_device_name(i),
                 "capability": list(torch.cuda.get_device_capability(i)),
                 "total_gib": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2)}
                for i in range(torch.cuda.device_count())
            ]
            info["cuda"]["bf16_supported"] = torch.cuda.is_bf16_supported()
            a = torch.randn(512, 512, device="cuda:0", dtype=torch.bfloat16)
            ref = (a.float() @ a.float()).cpu()
            err = ((a @ a).float().cpu() - ref).abs().max().item() / ref.abs().max().item()
            info["cuda"]["bf16_matmul_rel_err"] = err
            if torch.cuda.device_count() > 1:
                info["cuda"]["p2p_0_1"] = torch.cuda.can_device_access_peer(0, 1)
    except Exception as e:  # noqa: BLE001
        info["cuda_error"] = repr(e)
    info["nvidia_smi"] = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])
    info["nvidia_smi_topo"] = _run(["nvidia-smi", "topo", "-m"])
    info["nvcc"] = _run(["nvcc", "--version"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info["packages"], indent=2))
    print(info.get("cuda"))


if __name__ == "__main__":
    main()
