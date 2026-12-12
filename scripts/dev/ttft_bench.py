"""Time to first token of any OpenAI-compatible chat endpoint, by prompt length.

Every request starts with a random nonce and random words, so no engine can reuse a cached prefix. The reply is
capped at a few tokens: the clock stops at the first streamed token of any kind (reasoning or answer), measured
from the moment the request is sent. Prompt tokens come from the engine's usage report when it gives one.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import uuid
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.thermal import wait_if_hot  # noqa: E402

WORDS = ("river stone cloud window garden market engine paper silver forest bridge letter candle ocean hammer "
         "valley mirror planet basket copper lantern meadow saddle thunder velvet harbor anchor ribbon pepper "
         "marble falcon orchard timber whisper canyon pillow tunnel glacier compass blanket cipher meteor "
         "lighthouse carpet violin dragon island jungle kettle magnet nectar oyster pencil quartz rocket "
         "sandal tablet umbrella voyage wagon yogurt zipper").split()


def make_prompt(words: int, rng: random.Random) -> str:
    body = " ".join(rng.choice(WORDS) for _ in range(words))
    return f"Session {uuid.uuid4().hex}.\n\nBelow is a list of unrelated words.\n\n{body}\n\nReply with the single word OK."


def one_request(base: str, model: str, prompt: str, headers: dict, max_tokens: int) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.0, "top_k": 1, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first, usage, timings = None, None, None
    with requests.post(f"{base}/v1/chat/completions", json=body, headers=headers, stream=True, timeout=900) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        r.encoding = "utf-8"
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            j = json.loads(data)
            usage = j.get("usage") or usage
            timings = j.get("timings") or timings
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                if first is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")
                                      or d.get("tool_calls")):
                    first = time.perf_counter()
    return {"ttft_s": (first - t0) if first else None, "prompt_tokens": (usage or {}).get("prompt_tokens")
            or (timings or {}).get("prompt_n")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--sizes", default="16,512,2048,4500", help="approximate prompt lengths in words")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    rng = random.Random(1234)
    report = {"label": a.label, "mode": "ttft", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "sizes": {}}
    wait_if_hot("ttft warmup")
    one_request(a.base_url, a.model, make_prompt(16, rng), headers, a.max_tokens)
    for size in [int(s) for s in a.sizes.split(",")]:
        rows = []
        for _ in range(a.reps):
            wait_if_hot("ttft request")
            rows.append(one_request(a.base_url, a.model, make_prompt(size, rng), headers, a.max_tokens))
        t = [r["ttft_s"] for r in rows if r["ttft_s"]]
        pt = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
        med = statistics.median(t) if t else None
        ptok = int(statistics.median(pt)) if pt else None
        report["sizes"][str(size)] = {
            "prompt_tokens": ptok, "ttft_median_s": round(med, 3) if med else None,
            "ttft_min_s": round(min(t), 3) if t else None, "ttft_max_s": round(max(t), 3) if t else None,
            "ttft_stdev_s": round(statistics.pstdev(t), 3) if len(t) > 1 else None,
            "prefill_tok_per_s": round(ptok / med) if med and ptok else None, "runs": rows}
        write_json_atomic(Path(a.output), report)
        print(f"{a.label} ~{size} words: prompt {ptok} tok, ttft median {med:.3f}s "
              f"(min {min(t):.3f}, max {max(t):.3f})", flush=True)
    print(json.dumps({k: {x: v[x] for x in ("prompt_tokens", "ttft_median_s", "prefill_tok_per_s")}
                      for k, v in report["sizes"].items()}), flush=True)


if __name__ == "__main__":
    main()
