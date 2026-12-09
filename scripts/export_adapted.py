"""Export the best adapted assistant checkpoint to BF16 safetensors (+ manifest), then GGUF via llama.cpp."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.gguf_export import (  # noqa: E402
    convert_to_gguf,
    dump_inventory,
    export_safetensors_bf16,
    quantize_q8_0,
)
from gemma4_mtp.io_utils import read_json  # noqa: E402
from gemma4_mtp.model_loader import load_assistant  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--checkpoint", required=True, help="dir with assistant weights (e.g. runs/pilot/best)")
    ap.add_argument("--gguf", action="store_true", help="also convert to GGUF BF16 + Q8_0")
    ap.add_argument("--name", default=None, help="export under export/<name>/ (default: legacy export/ root)")
    args = ap.parse_args()
    cfg = config_from_args(args)
    base_dir = cfg.paths.export / args.name if args.name else cfg.paths.export
    asst = load_assistant(cfg, path=args.checkpoint, train=False, dtype="bfloat16")
    revs = cfg.paths.datasets / "manifests" / "model_revisions.json"
    out = export_safetensors_bf16(asst, cfg.paths.assistant_init, base_dir / "safetensors",
                                  {"target_model": cfg.models.target_id,
                                   "init_assistant": cfg.models.assistant_init_id,
                                   "revisions": read_json(revs) if revs.exists() else None})
    print("safetensors:", out)
    if args.gguf:
        g = base_dir / "gguf"
        g.mkdir(parents=True, exist_ok=True)
        bf16, q8 = g / f"mtp-{args.name or 'adapted'}-BF16.gguf", g / f"mtp-{args.name or 'adapted'}-Q8_0.gguf"
        convert_to_gguf(cfg.paths.llama_cpp, out, bf16, "bf16")
        dump_inventory(bf16, g / "tensor_inventory_bf16.json")
        quantize_q8_0(cfg.paths.llama_cpp, bf16, q8)
        print("gguf:", bf16, q8)


if __name__ == "__main__":
    main()
