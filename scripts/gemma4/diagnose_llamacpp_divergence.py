"""Why do greedy outputs differ with speculative decoding on? (llama.cpp)

Runs the same prompts in several server modes, recording the target's top-10 log-probabilities at every
generated position:

  base       no speculation (reference)
  mtp        speculative decoding with an MTP draft
  <extra>    controls without speculation that only change the numerical path (e.g. flash attention off,
             different ubatch size)

For every mode vs base it reports: how many outputs diverge, the top1-top2 gap of the reference at the first
divergence (a rounding flip happens only at tiny gaps; a verifier bug also diverges at large gaps) and the
numerical noise of that gap over all positions that share the same context.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_e2e import start_server  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.thermal import wait_if_hot  # noqa: E402


def complete_probs(port: int, ids: list[int], n_predict: int) -> dict:
    r = requests.post(f"http://127.0.0.1:{port}/completion", timeout=1800, json={
        "prompt": ids, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 1,
        "cache_prompt": False, "return_tokens": True, "n_probs": 10})
    r.raise_for_status()
    j = r.json()
    top = [{c["id"]: c["logprob"] for c in p["top_logprobs"]} for p in j["completion_probabilities"]]
    t = j.get("timings", {})
    return {"tokens": j["tokens"], "top": top, "draft_n": t.get("draft_n") or 0,
            "draft_accepted": t.get("draft_n_accepted") or 0}


def two_best(d: dict) -> list[tuple[int, float]]:
    return sorted(d.items(), key=lambda kv: -kv[1])[:2]


def pct(xs: list[float], q: float) -> float | None:
    return sorted(xs)[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def compare(base: list[dict], other: list[dict]) -> dict:
    gaps_at_div, noise, all_gaps, positions = [], [], [], 0
    for b, o in zip(base, other):
        k = next((i for i, (x, y) in enumerate(zip(b["tokens"], o["tokens"])) if x != y), None)
        end = min(len(b["tokens"]), len(o["tokens"])) if k is None else k + 1  # positions with equal context
        positions += end
        for i in range(end):
            (t1, p1), (t2, p2) = two_best(b["top"][i])
            all_gaps.append(p1 - p2)
            if t1 in o["top"][i] and t2 in o["top"][i]:
                noise.append(abs((o["top"][i][t1] - o["top"][i][t2]) - (p1 - p2)))
            if i == k:
                gaps_at_div.append(p1 - p2)
    n = len(gaps_at_div)
    return {
        "prompts": len(base), "diverged": n, "positions_compared": positions,
        "flip_rate_per_token": n / positions if positions else None,
        "reference_gap_at_divergence": {"median": pct(gaps_at_div, 0.5), "p90": pct(gaps_at_div, 0.9),
                                        "max": max(gaps_at_div) if gaps_at_div else None,
                                        "share_below_0.1": sum(g < 0.1 for g in gaps_at_div) / n if n else None,
                                        "share_below_0.5": sum(g < 0.5 for g in gaps_at_div) / n if n else None},
        "reference_gap_all_positions": {"median": pct(all_gaps, 0.5),
                                        "share_below_0.1": sum(g < 0.1 for g in all_gaps) / len(all_gaps)},
        "gap_noise": {"median": pct(noise, 0.5), "p99": pct(noise, 0.99), "max": max(noise) if noise else None},
        "gaps_at_divergence": gaps_at_div,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--mtp", required=True, help="MTP GGUF")
    ap.add_argument("--control", action="append", default=[], help="name=extra llama-server flags (space separated)")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    cfg = config_from_args(a)
    server = cfg.paths.llama_cpp / "build" / "bin" / "llama-server"
    target = cfg.paths.target_q8_gguf_dir / cfg.models.target_gguf_file
    pf = Path(a.prompts) if a.prompts else cfg.paths.datasets / "eval" / "eval_prompts.json"
    prompts = json.loads(pf.read_text(encoding="utf-8"))["prompts"][: a.n_prompts]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)
    ctx = max(len(p["ids"]) for p in prompts) + a.out_len + 64
    modes = [("base", None, []), ("mtp", Path(a.mtp), [])]
    modes += [(name, None, flags.split()) for name, flags in (c.split("=", 1) for c in a.control)]
    runs: dict[str, list[dict]] = {}
    report: dict = {"target": str(target), "mtp": a.mtp, "modes": {n: f for n, _, f in modes}, "vs_base": {}}
    for name, draft, extra in modes:
        proc = start_server(server, target, ctx, draft, 4, a.port, env, extra=extra)
        try:
            rows = []
            for p in prompts:
                wait_if_hot("divergence prompt")
                rows.append(complete_probs(a.port, p["ids"], a.out_len))
            runs[name] = rows
        finally:
            proc.terminate()
            proc.wait(timeout=60)
        if name != "base":
            report["vs_base"][name] = compare(runs["base"], runs[name])
            s = {k: v for k, v in report["vs_base"][name].items() if k != "gaps_at_divergence"}
            print(name, json.dumps(s), flush=True)
        write_json_atomic(Path(a.output), report)
    write_json_atomic(Path(a.output).with_suffix(".runs.json"), runs)
    print(a.output)


if __name__ == "__main__":
    main()
