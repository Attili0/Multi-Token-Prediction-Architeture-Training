"""How far did training move each part of the assistant? Relative update ||new - orig|| / ||orig|| per tensor.

  weight_drift.py --orig <assistant dir> --new name=<assistant dir> [--new ...]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--new", action="append", required=True)
    a = ap.parse_args()
    o = load_file(str(Path(a.orig) / "model.safetensors"))
    for spec in a.new:
        name, path = spec.split("=", 1)
        n = load_file(str(Path(path) / "model.safetensors"))
        keys = [k for k in o if k in n]
        rows = []
        for k in keys:
            d = n[k].float() - o[k].float()
            rows.append((k, o[k].numel(), float(d.norm() / o[k].float().norm()), float(d.abs().mean()),
                         float(o[k].float().abs().mean())))
        print(f"== {name}: {len(rows)} tensors")
        for k, num, rel, md, mw in sorted(rows, key=lambda r: -r[1])[:6]:
            print(f"  {k:55s} {num / 1e6:8.1f}M  rel {rel:.4f}  mean|d| {md:.2e}  mean|w| {mw:.2e}")
        big = [r for r in rows if r[1] < 1_000_000]
        print(f"  (small tensors: {len(big)}, median rel {sorted(r[2] for r in big)[len(big) // 2]:.4f})")
        emb = [k for k in keys if o[k].ndim == 2 and o[k].shape[0] > 100_000]
        for k in emb:
            d = (n[k].float() - o[k].float()).norm(dim=1)
            base = o[k].float().norm(dim=1).clamp_min(1e-8)
            r = d / base
            q = torch.quantile(r[torch.randperm(len(r))[:100000]], torch.tensor([0.1, 0.5, 0.9, 0.99]))
            print(f"  {k} per-row relative change quantiles p10/p50/p90/p99: " + " / ".join(f"{x:.4f}" for x in q.tolist()))
            print(f"  rows moved >1%: {float((r > 0.01).float().mean()):.1%}, >5%: {float((r > 0.05).float().mean()):.1%}")


if __name__ == "__main__":
    main()
