"""Assemble a training corpus tag from stores: train = weighted concatenation, val = a given store.

  build_mixture.py --out-tag mix_a --part p2/train.npz:1 --part p2/onpolicy_greedy_train.npz:3 \
                   --val p2/onpolicy_greedy_val.npz
`:N` repeats a part N times (integer up-weighting). Writes processed/<out-tag>/{train,val}.npz + manifest.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import TokenStore  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(); add_config_args(ap)
    ap.add_argument("--out-tag", required=True)
    ap.add_argument("--part", action="append", required=True)
    ap.add_argument("--val", action="append", required=True, help="repeatable: val parts are concatenated")
    ap.add_argument("--max-examples", type=int, default=0, help="optional cap per part before repeating")
    a = ap.parse_args(); cfg = config_from_args(a)
    proc = cfg.paths.datasets / "processed"
    exs, man = [], {"parts": []}
    for spec in a.part:
        path, _, rep = spec.partition(":")
        st = TokenStore.load(proc / path)
        n = len(st) if not a.max_examples else min(len(st), a.max_examples)
        base = [st[i] for i in range(n)]
        exs.extend(base * int(rep or 1))
        man["parts"].append({"path": path, "examples": n, "repeat": int(rep or 1), "tokens": int(sum(len(e.ids) for e in base))})
    out = proc / a.out_tag
    man["train"] = TokenStore.build(exs).save(out / "train.npz")
    vexs = []
    for v in a.val:
        vs = TokenStore.load(proc / v)
        vexs.extend(vs[i] for i in range(len(vs)))
    man["val"] = TokenStore.build(vexs).save(out / "val.npz")
    write_json_atomic(out / "mixture_manifest.json", man)
    print(man)


if __name__ == "__main__":
    main()
