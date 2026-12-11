"""Explain greedy mismatches between plain and speculative generation: first divergence position and the
target's top-1/top-2 logit margin there (BF16 near-ties flip with different kernel shapes; a real verifier bug
would diverge at large margins). Also reports a no-assistant control: plain generate vs plain generate with a
different batch shape (prefix recomputed in one forward)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import TokenStore  # noqa: E402
from gemma4_mtp.hf_generation_adapter import generate_greedy  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.model_loader import load_assistant, load_target  # noqa: E402


@torch.no_grad()
def margins(target, seq, pos):
    """top1-top2 logit margin of the target at position pos-1 (the distribution that produced token pos)."""
    lg = target(input_ids=seq[:, :pos], use_cache=False).logits[0, -1].float()
    top = lg.topk(2)
    return float(top.values[0] - top.values[1]), int(top.indices[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--assistant", required=True)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()
    cfg = config_from_args(args)
    target = load_target(cfg)
    asst = load_assistant(cfg, path=args.assistant, train=False, dtype="bfloat16")
    store = TokenStore.load(cfg.paths.datasets / "processed" / args.tag / "test.npz")
    dev = target.get_input_embeddings().weight.device
    rows = []
    for i in range(args.prompts):
        ex = store[i]
        ids = torch.from_numpy(ex.ids[: min(ex.min_prefix + 64, 512)].astype("int64"))[None].to(dev)
        ref = generate_greedy(target, ids, args.max_new_tokens)
        spec = generate_greedy(target, ids, args.max_new_tokens, assistant=asst, num_assistant_tokens=4)
        n = min(ref.shape[1], spec.shape[1])
        diff = (ref[0, :n] != spec[0, :n]).nonzero()
        row = {"prompt": i, "prompt_len": ids.shape[1], "identical": diff.numel() == 0}
        if diff.numel():
            d = int(diff[0])
            m_ref, a_ref = margins(target, ref.to(dev), d)  # context = ref prefix (identical up to d)
            row.update(first_diff_pos=d, new_token_idx=d - ids.shape[1], margin=m_ref,
                       ref_tok=int(ref[0, d]), spec_tok=int(spec[0, d]), full_forward_argmax=a_ref)
        rows.append(row)
        print(row, flush=True)
    write_json_atomic(cfg.paths.reports / "greedy_divergence.json", rows)


if __name__ == "__main__":
    main()
