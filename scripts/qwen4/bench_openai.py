"""Speed and loop benchmark against any OpenAI-compatible chat endpoint (llama.cpp, Strata, NInfer, vLLM).

  speed: greedy, fixed output budget, one request at a time -> tokens/s, time to first token.
  loop:  the model card's thinking-mode sampling, long budget -> share of responses that fall into a repetition loop.

Every response text is saved so loop rules can be re-scored later without rerunning.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from loop_detect import analyze  # noqa: E402
from prompts import PROMPTS, TOOLS  # noqa: E402

from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.thermal import wait_if_hot  # noqa: E402

# Qwen4-35B-A3B model card, thinking mode.
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}
ABORT_UNIT_REPEATS = 20  # in loop mode, stop a response that is unmistakably looping


def run_one(base: str, model: str, prompt: dict, params: dict, max_tokens: int, headers: dict,
            abort_on_loop: bool) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt["text"]}], "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, **params}
    if prompt.get("tools"):
        body["tools"] = TOOLS
    t0 = time.perf_counter()
    t_first = None
    reasoning: list[str] = []
    answer: list[str] = []
    usage, timings, finish, chunks, checked, aborted = None, None, None, 0, 0, False
    with requests.post(f"{base}/v1/chat/completions", json=body, headers=headers, stream=True, timeout=1800) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
        r.encoding = "utf-8"
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            j = json.loads(data)
            if "error" in j:
                raise RuntimeError(f"stream error: {j['error']}")
            usage = j.get("usage") or usage
            timings = j.get("timings") or timings
            for ch in j.get("choices") or []:
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta") or {}
                think = d.get("reasoning_content") or d.get("reasoning") or ""
                text = d.get("content") or ""
                for call in d.get("tool_calls") or []:
                    f = call.get("function") or {}
                    text += (f.get("name") or "") + (f.get("arguments") or "")
                if think or text:
                    t_first = t_first or time.perf_counter()
                    chunks += 1
                    reasoning.append(think)
                    answer.append(text)
            if abort_on_loop and chunks - checked >= 400:
                checked = chunks
                if analyze("".join(reasoning) + "\n" + "".join(answer), ABORT_UNIT_REPEATS)["unit_repeats"] \
                        >= ABORT_UNIT_REPEATS:
                    aborted, finish = True, "aborted_loop"
                    break
    t1 = time.perf_counter()
    think_s, answer_s = "".join(reasoning), "".join(answer)
    n_tok = (usage or {}).get("completion_tokens") or chunks
    gen_s = t1 - (t_first or t0)
    rec = {"prompt_id": prompt["id"], "kind": prompt["kind"], "finish": finish, "aborted": aborted,
           "completion_tokens": n_tok, "tokens_from_usage": bool(usage),
           "ttft_s": round((t_first or t1) - t0, 3), "total_s": round(t1 - t0, 3),
           "tps": round((n_tok - 1) / gen_s, 2) if gen_s > 0 and n_tok > 1 else None,
           "timings": timings, "reasoning": think_s, "answer": answer_s}
    rec.update(analyze(think_s + "\n" + answer_s))
    return rec


def metrics_snapshot(base: str, headers: dict) -> dict:
    """Counters about speculative decoding from a Prometheus ``/metrics`` endpoint, when the engine has one."""
    try:
        r = requests.get(f"{base}/metrics", headers=headers, timeout=5)
        if r.status_code != 200:
            return {}
    except requests.RequestException:
        return {}
    out = {}
    for line in r.text.splitlines():
        if line.startswith("#") or not any(k in line.lower() for k in ("spec", "draft", "accept", "mtp")):
            continue
        name, _, value = line.rpartition(" ")
        try:
            out[name] = float(value)
        except ValueError:
            pass
    return out


def summarize(rows: list[dict]) -> dict:
    tps = [r["tps"] for r in rows if r["tps"]]
    dn = sum((r["timings"] or {}).get("draft_n", 0) for r in rows)
    da = sum((r["timings"] or {}).get("draft_n_accepted", 0) for r in rows)
    return {"n": len(rows), "tps_median": round(statistics.median(tps), 1) if tps else None,
            "tps_mean": round(statistics.mean(tps), 1) if tps else None,
            "tokens_total": sum(r["completion_tokens"] for r in rows),
            "ttft_median_s": round(statistics.median(r["ttft_s"] for r in rows), 3) if rows else None,
            "loops": sum(r["loop"] for r in rows), "hit_limit": sum(r["finish"] == "length" for r in rows),
            "answers_with_cjk": sum(r["cjk_chars"] > 0 for r in rows),
            "acceptance": round(da / dn, 4) if dn else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True, help="e.g. http://qwen-llama:8080")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--mode", choices=["speed", "loop"], required=True)
    ap.add_argument("--label", required=True, help="engine and configuration, stored in the report")
    ap.add_argument("--max-tokens", type=int, default=None, help="default 256 (speed) / 6000 (loop)")
    ap.add_argument("--seeds", type=int, default=None, help="runs per prompt: default 1 (speed) / 2 (loop)")
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--prompts", default=None, help="comma separated prompt ids (default: all)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    max_tokens = a.max_tokens or (256 if a.mode == "speed" else 6000)
    seeds = a.seeds or (1 if a.mode == "speed" else 2)
    params = {"temperature": 0.0, "top_k": 1} if a.mode == "speed" else dict(SAMPLING)
    if a.presence_penalty is not None:
        params["presence_penalty"] = a.presence_penalty
    chosen = [p for p in PROMPTS if not a.prompts or p["id"] in a.prompts.split(",")]
    report = {"label": a.label, "mode": a.mode, "max_tokens": max_tokens, "params": params,
              "started": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": []}
    wait_if_hot("warmup")
    run_one(a.base_url, a.model, chosen[0], {**params, "seed": 0}, 32, headers, False)
    before = metrics_snapshot(a.base_url, headers)
    for seed in range(1, seeds + 1):
        for p in chosen:
            wait_if_hot("bench request")
            rec = run_one(a.base_url, a.model, p, {**params, "seed": seed}, max_tokens, headers, a.mode == "loop")
            rec["seed"] = seed
            report["rows"].append(rec)
            report["summary"] = summarize(report["rows"])
            after = metrics_snapshot(a.base_url, headers)
            report["metrics_delta"] = {k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)}
            write_json_atomic(Path(a.output), report)
            print(f"{a.label} seed {seed} {p['id']:18s} tok {rec['completion_tokens']:5d} tps {rec['tps']} "
                  f"finish {rec['finish']} loop {rec['loop']}", flush=True)
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
