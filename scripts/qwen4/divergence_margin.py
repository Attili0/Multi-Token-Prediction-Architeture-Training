"""Why does MTP change the text in llama.cpp? Check how close the race was where the two texts part ways.

For every prompt whose greedy text differs between the no-MTP run and the MTP run, find the first differing
character, ask the *no-MTP* server again with log-probabilities, and look at the token that covers that character:
the gap between the best and the second-best candidate, and whether the MTP run's token is one of the top candidates.
If numerical noise explains the difference, the gaps are tiny and the MTP token is the runner-up. Needs the
no-MTP llama-server running with the same settings as the stored run.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prompts import PROMPTS  # noqa: E402


def first_diff(a: str, b: str) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--nomtp-report", required=True)
    ap.add_argument("--mtp-report", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    rows = {}
    for key, path in (("A", a.nomtp_report), ("B", a.mtp_report)):
        for r in json.loads(Path(path).read_text(encoding="utf-8"))["rows"]:
            if r["seed"] == 1:
                rows[(key, r["prompt_id"])] = r
    out, margins_all = [], []
    for p in PROMPTS:
        if p.get("tools"):
            continue  # tool calls are not plain text; skip them
        ra, rb = rows[("A", p["id"])], rows[("B", p["id"])]
        ta, tb = ra["reasoning"], rb["reasoning"]
        if ra["reasoning"] + ra["answer"] == rb["reasoning"] + rb["answer"]:
            out.append({"prompt": p["id"], "identical": True})
            continue
        n = first_diff(ta, tb)
        if n >= min(len(ta), len(tb)):
            out.append({"prompt": p["id"], "identical": False, "note": "difference is after the reasoning"})
            continue
        body = {"model": "qwen", "messages": [{"role": "user", "content": p["text"]}], "max_tokens": 256,
                "temperature": 0.0, "top_k": 1, "seed": 1, "logprobs": True, "top_logprobs": 5}
        j = requests.post(f"{a.base_url}/v1/chat/completions", json=body, timeout=600).json()
        msg = j["choices"][0]
        toks = msg["logprobs"]["content"]
        raw = "".join(t["token"] for t in toks)
        got = msg["message"].get("reasoning_content") or ""
        off = raw.find(ta[:40])
        if got != ta or off < 0:
            out.append({"prompt": p["id"], "identical": False, "note": "no-MTP server did not reproduce the stored text"})
            continue
        starts, pos = [], 0
        for t in toks:
            starts.append(pos)
            pos += len(t["token"])
        for t in toks:
            tl = sorted(t["top_logprobs"], key=lambda x: -x["logprob"])
            if len(tl) > 1:
                margins_all.append(tl[0]["logprob"] - tl[1]["logprob"])
        target = off + n
        i = max(k for k, s in enumerate(starts) if s <= target)
        tl = sorted(toks[i]["top_logprobs"], key=lambda x: -x["logprob"])
        start_in_text = max(0, starts[i] - off)
        mtp_tail = tb[start_in_text:]
        rank = next((k for k, c in enumerate(tl) if c["token"] and mtp_tail.startswith(c["token"])), None)
        out.append({"prompt": p["id"], "identical": False, "char": n, "token_index": i, "token": toks[i]["token"],
                    "margin": round(tl[0]["logprob"] - tl[1]["logprob"], 4) if len(tl) > 1 else None,
                    "mtp_token_rank_among_top5": rank, "mtp_text": mtp_tail[:30], "nomtp_text": ta[start_in_text:][:30]})
    div = [r for r in out if "margin" in r and r["margin"] is not None]
    m = sorted(r["margin"] for r in div)
    summary = {"prompts": len(out), "identical": sum(r.get("identical", False) for r in out), "analysed": len(div),
               "margin_median": round(statistics.median(m), 4) if m else None,
               "margin_max": m[-1] if m else None,
               "margin_below_0.1": sum(x < 0.1 for x in m), "margin_below_0.5": sum(x < 0.5 for x in m),
               "mtp_token_was_runner_up": sum(r["mtp_token_rank_among_top5"] == 1 for r in div),
               "mtp_token_in_top5": sum(r["mtp_token_rank_among_top5"] is not None for r in div),
               "typical_margin_over_all_positions_median": round(statistics.median(margins_all), 3) if margins_all else None,
               "share_of_all_positions_with_margin_below_0.1": round(sum(x < 0.1 for x in margins_all) / len(margins_all), 4)
               if margins_all else None}
    Path(a.output).write_text(json.dumps({"summary": summary, "rows": out}, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in out:
        print({k: v for k, v in r.items() if k != "identical" or v})
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
