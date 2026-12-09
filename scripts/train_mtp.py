"""Train the assistant against the frozen target (explicit loop; resume-capable)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import TokenStore  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.model_loader import check_bf16_runtime, load_assistant, load_target, placement_report  # noqa: E402
from gemma4_mtp.trainer import run_training  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--tag", default="pilot", help="processed corpus tag")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    torch.manual_seed(cfg.training.seed)
    check_bf16_runtime(cfg.hardware.assistant_device)
    run_dir = cfg.paths.runs / (args.run_name or args.tag)
    target = load_target(cfg)
    assistant = load_assistant(cfg, dtype=cfg.training.master_weights_dtype)
    write_json_atomic(run_dir / "placement.json", {"target": placement_report(target),
                                                    "assistant": placement_report(assistant)})
    proc = cfg.paths.datasets / "processed" / args.tag
    summary = run_training(cfg, target, assistant, TokenStore.load(proc / "train.npz"),
                           TokenStore.load(proc / "val.npz"), run_dir, resume=not args.no_resume)
    print(summary)


if __name__ == "__main__":
    main()
