"""Paired statistics over per-prompt llama.cpp benchmark records (bench_e2e.py output).

series spec: label=path.json:variant . The first --series is the no-MTP baseline, the second the reference MTP
(usually the original assistant); every other series is compared with both using a paired bootstrap over prompts.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load(spec: str):
    label, rest = spec.split("=", 1)
    path, var = rest.rsplit(":", 1)
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = d["variants"][var]["rows"]
    return label, rows, d["prompt_set_sha256"]


def pooled_acc(rows, ix):
    dn = sum(rows[i]["draft_n"] for i in ix)
    return sum(rows[i]["draft_accepted"] for i in ix) / dn if dn else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", action="append", required=True)
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    S = [load(s) for s in a.series]
    assert len({s[2] for s in S}) == 1, "series use different prompt sets"
    n = len(S[0][1])
    base, ref = S[0], S[1] if len(S) > 1 else None
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(a.boot)]
    out = {"n_prompts": n, "series": {}}
    log_ratio = lambda rows, ix: float(np.mean([math.log(rows[i]["tps"] / base[1][i]["tps"]) for i in ix]))  # noqa: E731
    for label, rows, _ in S:
        allix = list(range(n))
        r = {"tps_median": float(np.median([x["tps"] for x in rows])),
             "acceptance": pooled_acc(rows, allix) if label != base[0] else None,
             "mean_accepted_per_cycle_proxy": None,
             "speedup_geomean_vs_base": math.exp(log_ratio(rows, allix)),
             "same_tokens_as_base_prompts": sum(1 for i in allix if rows[i]["tokens"] == base[1][i]["tokens"])}
        if label != base[0]:
            b = [math.exp(log_ratio(rows, ix)) for ix in boots]
            r["speedup_ci95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
            doms = sorted({x["domain"] for x in rows})
            r["per_domain"] = {d: {"acceptance": pooled_acc(rows, [i for i in allix if rows[i]["domain"] == d]),
                                   "speedup": math.exp(log_ratio(rows, [i for i in allix if rows[i]["domain"] == d]))}
                               for d in doms}
            for tag, other in (("vs_ref", ref),):
                if other and other[0] != label:
                    da = [pooled_acc(rows, ix) - pooled_acc(other[1], ix) for ix in boots]
                    dl = [log_ratio(rows, ix) - log_ratio(other[1], ix) for ix in boots]
                    r[tag] = {"ref": other[0],
                              "delta_acceptance": pooled_acc(rows, allix) - pooled_acc(other[1], allix),
                              "delta_acceptance_ci95": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
                              "speed_ratio": math.exp(log_ratio(rows, allix) - log_ratio(other[1], allix)),
                              "speed_ratio_ci95": [math.exp(float(np.percentile(dl, 2.5))), math.exp(float(np.percentile(dl, 97.5)))]}
        out["series"][label] = r
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
