"""How much GPU memory does the trainable assistant need per drafting window? (input to the placement calculation)

Loads ONLY the assistant (FP32 + fused AdamW, as in training), feeds synthetic shared KV of the maximum length through
the real rollout + loss + backward + optimizer step, and reports the peak allocation for several window batch sizes,
with gradient checkpointing on and off. No target model, so it runs in about a minute.

  probe_memory.py --config configs/p2.yaml --out /data/.../reports/probe_memory.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from gemma4_mtp.assistant_runner import rollout  # noqa: E402
from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.distillation_loss import distillation_loss  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.model_loader import load_assistant, to_dtype  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(); add_config_args(ap)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kv-len", type=int, default=1023)
    ap.add_argument("--widths", default="8,16,32")
    a = ap.parse_args(); cfg = config_from_args(a)
    dev = cfg.hardware.assistant_device
    asst = load_assistant(cfg, dtype=cfg.training.master_weights_dtype)
    asst.train()
    tc = asst.config.get_text_config()
    # shared KV shapes come from the TARGET's config (its producer layers)
    tj = json.loads((cfg.paths.target_bf16 / "config.json").read_text())
    tj = tj.get("text_config", tj)
    backbone = asst.config.backbone_hidden_size
    vocab, T, H = tj["vocab_size"], a.kv_len, cfg.training.draft_horizon
    autocast = to_dtype(cfg.training.dtype)
    opt = torch.optim.AdamW(asst.parameters(), lr=0.0, fused=True)  # lr 0: weights untouched, state allocated
    embed = torch.nn.Embedding(vocab, backbone, device="cpu", dtype=torch.bfloat16)  # stays on CPU: target's, not ours
    res: dict = {"kv_len": T, "runs": []}

    # allocate the optimizer state once so every measurement includes it
    for p in asst.parameters():
        p.grad = torch.zeros_like(p)
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    res["assistant_plus_adam_gib"] = torch.cuda.memory_allocated(dev) / 2**30

    for ckpt in (True, False):
        (asst.gradient_checkpointing_enable if ckpt else asst.gradient_checkpointing_disable)()
        for w in [int(x) for x in a.widths.split(",")]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            try:
                kv = {"sliding_attention": tuple(torch.randn(w, tj["num_key_value_heads"], T, tj["head_dim"], device=dev, dtype=torch.bfloat16) for _ in range(2)),
                      "full_attention": tuple(torch.randn(w, tj["num_global_key_value_heads"], T, tj["global_head_dim"], device=dev, dtype=torch.bfloat16) for _ in range(2))}
                ids = torch.randint(3, 1000, (w, H))
                hidden = torch.randn(w, 1, backbone, device=dev, dtype=torch.bfloat16)
                teacher = torch.randn(w, H, vocab, device=dev, dtype=torch.bfloat16)
                times = []
                for _ in range(3):
                    torch.cuda.synchronize(dev); t0 = time.perf_counter()
                    with torch.autocast(device_type="cuda", dtype=autocast):
                        logits, _ = rollout(asst, embed, ids, hidden, kv, T, H)
                    distillation_loss(logits, teacher, cfg.loss.horizon_weights).loss.backward()
                    torch.cuda.synchronize(dev); times.append(time.perf_counter() - t0)
                    del logits
                    opt.step(); opt.zero_grad(set_to_none=True)
                r = {"checkpointing": ckpt, "windows": w, "peak_gib": torch.cuda.max_memory_allocated(dev) / 2**30,
                     "seconds_fwd_bwd": min(times)}
                del kv, hidden, teacher
            except torch.OutOfMemoryError:
                r = {"checkpointing": ckpt, "windows": w, "peak_gib": None, "oom": True}
                opt.zero_grad(set_to_none=True)
            res["runs"].append(r)
            print(r, flush=True)
    write_json_atomic(Path(a.out), res)
    print("assistant+adam GiB", res["assistant_plus_adam_gib"])


if __name__ == "__main__":
    main()
