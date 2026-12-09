"""Phase A: static architecture audit -> architecture_audit.json (fails on incompatibility)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gemma4_mtp.architecture_audit import audit  # noqa: E402
from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.io_utils import read_json, write_json_atomic  # noqa: E402
from gemma4_mtp.tokenizer_utils import assert_tokenizers_aligned, load_tokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    cfg = config_from_args(args)
    rep = audit(cfg.paths.target_bf16, cfg.paths.assistant_init)
    rep["tokenizer"] = assert_tokenizers_aligned(
        load_tokenizer(cfg.paths.target_bf16), load_tokenizer(cfg.paths.assistant_init)
    )
    mf = cfg.paths.datasets / "manifests" / "model_revisions.json"
    if mf.exists():
        rep["revisions"] = read_json(mf)
    out = Path(args.output) if args.output else cfg.paths.reports / "architecture_audit.json"
    write_json_atomic(out, rep)
    print(f"wrote {out}; ok={rep['ok']}")
    if not rep["ok"]:
        for e in rep["errors"]:
            print("ERROR:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
