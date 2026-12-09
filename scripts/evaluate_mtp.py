"""Evaluate assistants on the held-out split (teacher-forced KL/top-1/accepted length per domain),
and optionally greedy-equivalence + acceptance with the official HF speculative path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import TokenStore  # noqa: E402
from gemma4_mtp.hf_generation_adapter import SpecStats, count_acceptance, generate_greedy  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.model_loader import load_assistant, load_target, to_dtype  # noqa: E402
from gemma4_mtp.trainer import evaluate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--assistant", action="append", required=True, help="name=path (repeatable)")
    ap.add_argument("--batches", type=int, default=256)
    ap.add_argument("--hf-generate", type=int, default=0, help="N prompts for greedy-equivalence/acceptance")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    cfg = config_from_args(args)
    target = load_target(cfg)
    store = TokenStore.load(cfg.paths.datasets / "processed" / args.tag / f"{args.split}.npz")
    embed_fn = target.get_input_embeddings()
    report: dict = {"split": args.split, "assistants": {}}
    for spec in args.assistant:
        name, path = spec.split("=", 1)
        asst = load_assistant(cfg, path=path, train=False, dtype="bfloat16")
        res = {"teacher_forced": evaluate(cfg, target, asst, store, embed_fn, to_dtype("bfloat16"), args.batches)}
        if args.hf_generate:
            eq, stats = [], SpecStats()
            for i in range(args.hf_generate):
                ex = store[i]
                ids = torch.from_numpy(ex.ids[: min(ex.min_prefix + 64, 512)].astype("int64"))[None].to(embed_fn.weight.device)
                ref = generate_greedy(target, ids, args.max_new_tokens)
                with count_acceptance(stats):
                    spec_out = generate_greedy(target, ids, args.max_new_tokens, assistant=asst,
                                               num_assistant_tokens=cfg.training.draft_horizon)
                n = min(ref.shape[1], spec_out.shape[1])
                eq.append(bool((ref[:, :n] == spec_out[:, :n]).all()))
            res["hf_greedy"] = {"identical": sum(eq), "total": len(eq), **stats.as_dict()}
        report["assistants"][name] = res
        del asst
        torch.cuda.empty_cache()
    out = Path(args.output) if args.output else cfg.paths.reports / f"eval_{args.split}_{args.tag}.json"
    write_json_atomic(out, report)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
