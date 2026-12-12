"""Tables from the benchmark reports: speed per configuration, loop test, and output equality with/without MTP.

usage: python summarize.py <reports-dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

KINDS = ["agent", "reasoning", "code", "portuguese"]


def tok_per_s(rows: list[dict]) -> float | None:
    """Output tokens per second of generation time, over all rows (time to first token excluded)."""
    rows = [r for r in rows if r["tps"]]
    seconds = sum((r["completion_tokens"] - 1) / r["tps"] for r in rows)
    return sum(r["completion_tokens"] - 1 for r in rows) / seconds if seconds else None


def acceptance(report: dict) -> float | None:
    """Share of drafted tokens accepted: from per-response timings, else from the engine's /metrics counters."""
    acc = report["summary"].get("acceptance")
    if acc is not None:
        return acc
    delta = report.get("metrics_delta") or {}
    drafted = sum(v for k, v in delta.items() if "draft_tokens_total" in k and "accepted" not in k)
    accepted = sum(v for k, v in delta.items() if "accepted_tokens_total" in k or "accepted_draft_tokens_total" in k)
    return accepted / drafted if drafted else None


def texts(report: dict) -> dict:
    return {(r["prompt_id"], r["seed"]): r["reasoning"] + r["answer"] for r in report["rows"]}


def main() -> None:
    reports = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(sys.argv[1]).glob("*.json"))
               if p.stem.startswith(("speed_", "loop_", "ttft_", "agent_"))}
    print("| speed run | n | tok/s | " + " | ".join(KINDS) + " | drafts accepted |")
    print("|---|---|---|" + "---|" * len(KINDS) + "---|")
    for name, rep in reports.items():
        if not name.startswith("speed_"):
            continue
        by_kind = [tok_per_s([r for r in rep["rows"] if r["kind"] == k]) for k in KINDS]
        acc = acceptance(rep)
        print(f"| {name[6:]} | {len(rep['rows'])} | {tok_per_s(rep['rows']):.1f} | "
              + " | ".join(f"{v:.0f}" if v else "-" for v in by_kind)
              + f" | {f'{acc:.0%}' if acc is not None else '-'} |")
    print("\n| loop run | responses | loops | used all 6000 tokens | with CJK characters | tok/s |")
    print("|---|---|---|---|---|---|")
    for name, rep in reports.items():
        if not name.startswith("loop_"):
            continue
        s = rep["summary"]
        print(f"| {name[5:]} | {s['n']} | {s['loops']} | {s['hit_limit']} | {s['answers_with_cjk']} | "
              f"{tok_per_s(rep['rows']):.1f} |")
    ttft = {n: r for n, r in reports.items() if n.startswith("ttft_")}
    if ttft:
        sizes = sorted({int(s) for r in ttft.values() for s in r["sizes"]})
        tokens = {s: next((r["sizes"][str(s)]["prompt_tokens"] for r in ttft.values() if str(s) in r["sizes"]), None)
                  for s in sizes}
        print("\n| time to first token (s, median of 5) | " + " | ".join(f"~{tokens[s]} tok" for s in sizes) + " |")
        print("|---|" + "---|" * len(sizes))
        for name, rep in ttft.items():
            cells = [rep["sizes"].get(str(s), {}).get("ttft_median_s") for s in sizes]
            print(f"| {name[5:]} | " + " | ".join(f"{c:.3f}" if c else "-" for c in cells) + " |")
    agent = {n: r for n, r in reports.items() if n.startswith("agent_")}
    if agent:
        print("\n| agent run | conversations | stuck | solved | ended with an answer | ran out of turns | "
              "truncated | tok/s |")
        print("|---|---|---|---|---|---|---|---|")
        for name, rep in agent.items():
            s = rep["summary"]
            print(f"| {name[6:]} | {s['n']} | {s['stuck']} | {s['solved']} | {s['answered']} | "
                  f"{s['ran_out_of_turns']} | {s['truncated']} | {s['tps']} |")
    print("\n| without MTP | with MTP | identical outputs |")
    print("|---|---|---|")
    pairs = [("speed_llama_ram_nomtp", "speed_llama_ram_mtp3"), ("speed_strata_nomtp", "speed_strata_mtp4"),
             ("speed_ninfer_nomtp", "speed_ninfer_mtp3"), ("speed_vllm_nomtp", "speed_vllm_mtp3"),
             ("speed_vllm_nomtp_compact", "speed_vllm_mtp3"),
             ("loop_llama_nomtp", "loop_llama_mtp3"), ("loop_strata_nomtp_noguard", "loop_strata_mtp4_noguard"),
             ("loop_ninfer_nomtp", "loop_ninfer_mtp3"), ("loop_vllm_nomtp", "loop_vllm_mtp3")]
    for a, b in pairs:
        if a in reports and b in reports:
            x, y = texts(reports[a]), texts(reports[b])
            keys = x.keys() & y.keys()
            print(f"| {a} | {b} | {sum(x[k] == y[k] for k in keys)} / {len(keys)} |")


if __name__ == "__main__":
    main()
