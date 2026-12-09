"""Tokenize raw shards into train/val/test stores (doc-level split, optional on-policy continuations)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.dataset_builder import build_stores  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.tokenizer_utils import load_tokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--no-on-policy", action="store_true", help="skip target-generated continuations")
    args = ap.parse_args()
    cfg = config_from_args(args)
    tok = load_tokenizer(cfg.paths.target_bf16)
    target = None
    if cfg.corpus.on_policy_fraction > 0 and not args.no_on_policy:
        from gemma4_mtp.model_loader import load_target

        target = load_target(cfg)
    stores = build_stores(cfg, tok, cfg.paths.datasets / cfg.corpus.raw_subdir, target=target, seed=cfg.training.seed)
    stats = stores.pop("_stats")
    out_dir = cfg.paths.datasets / "processed" / args.tag
    manifest = {"config_corpus": cfg.corpus.model_dump(), "per_source": stats, "splits": {}}
    for name, store in stores.items():
        manifest["splits"][name] = store.save(out_dir / f"{name}.npz")
        print(name, manifest["splits"][name])
    write_json_atomic(out_dir / "processed_manifest.json", manifest)


if __name__ == "__main__":
    main()
