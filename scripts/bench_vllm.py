"""vLLM counterpart of bench_e2e.py: same prompt sets, greedy decoding, same per-prompt record format.

Runs *inside* the official vLLM container against its local server (standard library only), one variant per call;
variants are merged into the output file so analyze_e2e.py can read it. Draft/accepted counts come from the
server's Prometheus counters, read before and after each (sequential) request.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "gemma4_mtp"))

from thermal import wait_if_hot  # noqa: E402  (stdlib-only module, imported without the torch package)

DRAFT = "vllm:spec_decode_num_draft_tokens_total"
ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"


def counters(base_url: str) -> dict[str, float]:
    text = urllib.request.urlopen(f"{base_url}/metrics", timeout=30).read().decode()
    out = {DRAFT: 0.0, ACCEPTED: 0.0}
    for line in text.splitlines():
        for name in out:
            if line.startswith(name + "{") or line.startswith(name + " "):
                out[name] += float(line.rsplit(" ", 1)[1])
    return out


def complete(base_url: str, ids: list[int], n: int) -> dict:
    body = {"model": "target", "prompt": ids, "max_tokens": n, "temperature": 0.0, "seed": 1, "stream": True,
            "stream_options": {"include_usage": True}, "logprobs": 5, "return_tokens_as_token_ids": True}
    req = urllib.request.Request(f"{base_url}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    tokens, top, t_first, t_last, n_first, usage = [], [], None, None, 0, {}
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            if not chunk.get("choices"):
                continue
            lp = chunk["choices"][0].get("logprobs") or {}
            new = [int(t.split(":")[1]) for t in lp.get("tokens", [])]
            if not new:
                continue
            now = time.perf_counter()
            if t_first is None:
                t_first, n_first = now, len(new)
            t_last = now
            tokens += new
            top += [{int(k.split(":")[1]): v for k, v in d.items()} for d in lp.get("top_logprobs", [])]
    n_gen = usage.get("completion_tokens", len(tokens))
    decode_s = (t_last - t_first) if t_first and t_last else 0.0
    return {"tokens": tokens, "top": top, "n_gen": n_gen, "ttft_ms": (t_first - t0) * 1000 if t_first else None,
            "tps": (n_gen - n_first) / decode_s if decode_s > 0 else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--variant", required=True, help="name stored in the output file")
    ap.add_argument("--draft", default=None, help="assistant path, only recorded")
    ap.add_argument("--draft-n-max", type=int, default=4)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    doc = json.loads(Path(a.prompts).read_text(encoding="utf-8"))
    prompts = doc["prompts"][: a.n_prompts]
    for p in prompts[: a.warmup]:
        complete(a.url, p["ids"], 16)
    rows, tops = [], []
    for p in prompts:
        wait_if_hot("vllm prompt")
        before = counters(a.url)
        r = complete(a.url, p["ids"], a.out_len)
        after = counters(a.url)
        rows.append({"domain": p["domain"], "doc_id": p["doc_id"], "tokens": r["tokens"], "tps": r["tps"],
                     "ttft_ms": r["ttft_ms"], "itl_ms": 1000 / r["tps"] if r["tps"] else None, "n_gen": r["n_gen"],
                     "draft_n": int(after[DRAFT] - before[DRAFT]),
                     "draft_accepted": int(after[ACCEPTED] - before[ACCEPTED])})
        tops.append(r["top"])
    out = Path(a.output)
    res = json.loads(out.read_text()) if out.exists() else {
        "engine": "vllm", "prompt_set_sha256": doc["sha256"], "out_len": a.out_len, "variants": {}}
    res["variants"][a.variant] = {"draft": a.draft, "draft_n_max": a.draft_n_max if a.draft else None, "rows": rows}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    os.replace(tmp, out)
    out.with_name(f"{out.stem}.{a.variant}.top.json").write_text(json.dumps(tops))
    tps = sorted(r["tps"] for r in rows if r["tps"])
    dn, da = sum(r["draft_n"] for r in rows), sum(r["draft_accepted"] for r in rows)
    print(f"{a.variant}: tps median {tps[len(tps) // 2]:.1f}  acceptance {da / dn if dn else float('nan'):.4f}")


if __name__ == "__main__":
    main()
