"""Capacity test corpus: N fixed on-policy sequences used as BOTH train and val (memorisation test).

If the 422M-parameter assistant cannot drive KL/CE toward zero and top-1 toward 1.0 on a few hundred windows,
the architecture/optimisation is the bottleneck (culprit 1/2). If it can, capacity is not the limit and the
generalisation gap (train vs. held-out) is what remains.

  make_overfit_set.py --src p2/onpolicy_greedy_train.npz --n 16 --out-tag overfit16
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import TokenStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(); add_config_args(ap)
    ap.add_argument("--src", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out-tag", required=True)
    a = ap.parse_args(); cfg = config_from_args(a)
    proc = cfg.paths.datasets / "processed"
    st = TokenStore.load(proc / a.src)
    # deterministic: evenly spaced examples, so domains are mixed
    idx = [int(i * len(st) / a.n) for i in range(a.n)]
    small = TokenStore.build([st[i] for i in idx])
    out = proc / a.out_tag
    print(small.save(out / "train.npz"))
    print(small.save(out / "val.npz"))


if __name__ == "__main__":
    main()
