"""Control (no assistant): does incremental KV-cache greedy decoding agree with a full forward over the result?"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402
from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import TokenStore  # noqa: E402
from gemma4_mtp.hf_generation_adapter import generate_greedy  # noqa: E402
from gemma4_mtp.model_loader import load_target  # noqa: E402

def main() -> None:
    ap = argparse.ArgumentParser(); add_config_args(ap)
    ap.add_argument("--prompts", type=int, default=8); ap.add_argument("--new", type=int, default=96)
    args = ap.parse_args(); cfg = config_from_args(args)
    target = load_target(cfg)
    print("attn_impl:", getattr(target.config.get_text_config(), "_attn_implementation", None))
    store = TokenStore.load(cfg.paths.datasets / "processed" / "pilot" / "test.npz")
    dev = target.get_input_embeddings().weight.device
    for i in range(args.prompts):
        ex = store[i]
        ids = torch.from_numpy(ex.ids[: min(ex.min_prefix + 64, 512)].astype("int64"))[None].to(dev)
        ref = generate_greedy(target, ids, args.new)
        with torch.no_grad():
            lg = target(input_ids=ref, use_cache=False).logits[0].float()
        p = ids.shape[1]
        am = lg[p - 1 : -1].argmax(-1).cpu(); gen = ref[0, p:].cpu()
        bad = (am != gen).nonzero().flatten().tolist()
        top = lg[p - 1 : -1].topk(2, dim=-1).values; mg = (top[:, 0] - top[:, 1]).cpu()
        print(i, "mismatch positions:", bad[:6], "margins:", [round(float(mg[b]), 2) for b in bad[:6]], flush=True)

if __name__ == "__main__":
    main()
