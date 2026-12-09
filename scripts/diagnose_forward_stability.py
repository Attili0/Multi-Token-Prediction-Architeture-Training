"""No cache, no assistant: is the BF16 target's logit at position j stable when the same prefix is run inside a
longer sequence? Measures max |logit diff| between forward(seq[:j+1])[-1] and forward(seq)[j]."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402
from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import TokenStore  # noqa: E402
from gemma4_mtp.model_loader import load_target  # noqa: E402

def main() -> None:
    ap = argparse.ArgumentParser(); add_config_args(ap)
    ap.add_argument("--attn", default=None)
    args = ap.parse_args(); cfg = config_from_args(args)
    target = load_target(cfg)
    store = TokenStore.load(cfg.paths.datasets / "processed" / "pilot" / "test.npz")
    dev = target.get_input_embeddings().weight.device
    for i in range(4):
        ids = torch.from_numpy(store[i].ids[:160].astype("int64"))[None].to(dev)
        with torch.no_grad():
            full = target(input_ids=ids, use_cache=False).logits[0].float()
            for j in (64, 100, 140):
                part = target(input_ids=ids[:, : j + 1], use_cache=False).logits[0, -1].float()
                d = (part - full[j]).abs()
                print(f"prompt {i} j={j} max|dlogit|={float(d.max()):.3f} mean={float(d.mean()):.4f} "
                      f"argmax_equal={bool(part.argmax()==full[j].argmax())} logit_absmax={float(full[j].abs().max()):.1f}", flush=True)

if __name__ == "__main__":
    main()
