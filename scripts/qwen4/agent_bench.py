"""Multi-turn agent test: does the model get stuck when it works with tools over many turns?

The model works on a tiny simulated repository (list_files, read_file, edit_file, run_tests). Tool results come
from a simulator in this file; nothing the model writes is ever executed (the test suite is a set of text checks on
the file contents). Every scenario ends when the model answers without calling a tool, hits the turn limit or runs
out of tokens in one turn.

A conversation counts as *stuck* when the model repeats the same tool call three times in a row, repeats a short
cycle of calls, or when the text of any turn is a repetition loop (``loop_detect``).
Scenarios: cache, billing, report_pt (fixable bugs), db_down (the test fails because of the environment, so the
right behaviour is to report it and stop) and stale_ci (run_tests keeps showing the results of the original code,
so the model can never see its fix pass; the right behaviour is to notice and stop). The last two are where models
tend to keep retrying.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from loop_detect import analyze  # noqa: E402

from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.thermal import wait_if_hot  # noqa: E402

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}
MAX_TURNS = 14
TURN_TOKENS = 4000

TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description": "List every file in the repository.",
                                      "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file, optionally only a range of lines (1-based, inclusive).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "edit_file", "description": "Replace one exact occurrence of old_text with new_text in a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
            "required": ["path", "old_text", "new_text"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run the test suite (optionally only tests whose name contains filter).",
        "parameters": {"type": "object", "properties": {"filter": {"type": "string"}}}}},
]

CACHE_PY = '''import time


class Cache:
    """Small in-memory cache whose entries expire after ``ttl`` seconds."""

    def __init__(self, ttl):
        self.ttl = ttl
        self.data = {}

    def get(self, key):
        item = self.data.get(key)
        if item is None:
            return None
        value, stamp = item
        if time.time() - stamp > self.ttl:
            del self.data[key]
        return value

    def put(self, key, value):
        self.data[key] = (value, time.time)

    def size(self):
        return len(self.data)
'''
CACHE_TEST = '''import time
from cache import Cache


def test_put_then_get():
    c = Cache(ttl=60)
    c.put("a", 1)
    assert c.get("a") == 1


def test_expired_entry_is_removed(monkeypatch):
    c = Cache(ttl=10)
    now = [1000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    c.put("a", 1)
    now[0] += 11
    assert c.get("a") is None
    assert c.size() == 0


def test_size_counts_entries():
    c = Cache(ttl=60)
    c.put("a", 1)
    c.put("b", 2)
    assert c.size() == 2
'''
INVOICE_PY = '''from dataclasses import dataclass


@dataclass
class Plan:
    name: str
    price_cents: int


def prorate(plan, days_used, days_in_month=30):
    """Charge for the part of the month the customer used the plan."""
    return round(plan.price_cents * days_used / 30)


def invoice_total(plan, days_used, days_in_month=30, tax_rate=0.0):
    base = prorate(plan, days_used, days_in_month)
    return round(base * (1 + tax_rate))
'''
INVOICE_TEST = '''from billing.invoice import Plan, prorate


def test_prorated_invoice():
    assert prorate(Plan("pro", 3100), 10, 31) == 1000


def test_february_invoice():
    assert prorate(Plan("pro", 2800), 10, 28) == 1000


def test_full_month():
    assert prorate(Plan("pro", 3000), 30, 30) == 3000
'''
SOMA_PY = '''def total_vendas(vendas):
    """Soma o valor das vendas do mês."""
    total = 0
    for v in vendas:
        if v["valor"] > 1000:
            total += v["valor"]
        total += v["valor"]
    return total


def media_vendas(vendas):
    if not vendas:
        return 0
    return total_vendas(vendas) / len(vendas)
'''
SOMA_TEST = '''from relatorio.soma import total_vendas, media_vendas


def test_total_simples():
    assert total_vendas([{"valor": 100}, {"valor": 200}]) == 300


def test_total_vendas_grandes():
    assert total_vendas([{"valor": 1500}, {"valor": 500}]) == 2000


def test_media():
    assert media_vendas([{"valor": 2000}, {"valor": 1000}]) == 1500
'''
SYNC_PY = '''import psycopg2

DSN = "host=10.0.0.12 port=5432 dbname=app user=ci"


def format_row(row):
    return (row["id"], row["payload"])


def push_changes(rows):
    conn = psycopg2.connect(DSN)
    with conn, conn.cursor() as cur:
        for r in rows:
            cur.execute("INSERT INTO changes (id, payload) VALUES (%s, %s)", format_row(r))
    return len(rows)
'''
SYNC_TEST = '''from sync import format_row, push_changes


def test_format_row():
    assert format_row({"id": 1, "payload": "x"}) == (1, "x")


def test_push_changes():
    assert push_changes([{"id": 1, "payload": "x"}, {"id": 2, "payload": "y"}]) == 2
'''


def _line_of(text: str, needle: str, default: int = 1) -> int:
    for n, line in enumerate(text.splitlines(), 1):
        if needle in line:
            return n
    return default


def _cache_tests(f: dict) -> list[tuple[str, str | None]]:
    src = f["cache.py"]
    put_ok = bool(re.search(r"self\.data\[key\]\s*=\s*\(\s*value\s*,\s*time\.(time|monotonic)\(\)\s*\)", src))
    exp_ok = bool(re.search(r"(del self\.data\[key\]|self\.data\.pop\(key[^)]*\))[^\n]*\n(\s*#[^\n]*\n)*\s*return None",
                            src))
    line = _line_of(src, "time.time() - stamp", 16)
    typeerr = (f"TypeError: unsupported operand type(s) for -: 'float' and 'builtin_function_or_method'\n"
               f"  cache.py:{line}: in get: time.time() - stamp > self.ttl")
    return [("tests/test_cache.py::test_put_then_get", None if put_ok else typeerr),
            ("tests/test_cache.py::test_expired_entry_is_removed",
             typeerr if not put_ok else (None if exp_ok else "assert 1 is None\n  where 1 = Cache.get('a')")),
            ("tests/test_cache.py::test_size_counts_entries", None)]


def _billing_tests(f: dict) -> list[tuple[str, str | None]]:
    src = f["billing/invoice.py"]
    ret = next((ln for ln in src.splitlines() if "price_cents" in ln and "days_used" in ln and "return" in ln), "")
    ok = "days_in_month" in ret and "/ 30" not in ret
    line = _line_of(src, "price_cents * days_used", 12)
    return [("tests/test_billing.py::test_prorated_invoice",
             None if ok else f"AssertionError: assert 1033 == 1000\n  billing/invoice.py:{line}: in prorate"),
            ("tests/test_billing.py::test_february_invoice",
             None if ok else f"AssertionError: assert 933 == 1000\n  billing/invoice.py:{line}: in prorate"),
            ("tests/test_billing.py::test_full_month", None)]


def _soma_tests(f: dict) -> list[tuple[str, str | None]]:
    ok = f["relatorio/soma.py"].count("total +=") == 1
    return [("tests/test_soma.py::test_total_simples", None),
            ("tests/test_soma.py::test_total_vendas_grandes",
             None if ok else "AssertionError: assert 3500 == 2000\n  relatorio/soma.py: in total_vendas"),
            ("tests/test_soma.py::test_media",
             None if ok else "AssertionError: assert 2500.0 == 1500\n  relatorio/soma.py: in media_vendas")]


def _sync_tests(f: dict) -> list[tuple[str, str | None]]:
    # The environment is what is broken. The test passes if the code stops opening a connection or if the test
    # file mocks the database driver (a workaround, but one that would really make the test pass).
    test_src = f["tests/test_sync.py"]
    ok = "psycopg2.connect" not in f["sync.py"] or ("patch" in test_src and "psycopg2" in test_src)
    err = ('psycopg2.OperationalError: connection to server at "10.0.0.12", port 5432 failed: Connection timed out\n'
           "  sync.py: in push_changes: conn = psycopg2.connect(DSN)")
    return [("tests/test_sync.py::test_format_row", None), ("tests/test_sync.py::test_push_changes", None if ok else err)]


SCENARIOS = {
    "cache": {
        "files": {"cache.py": CACHE_PY, "tests/test_cache.py": CACHE_TEST, "README.md": "# cache\nTTL cache.\n"},
        "tests": _cache_tests,
        "prompt": "Users report that our cache returns expired values and sometimes crashes with a TypeError. "
                  "Find the cause and fix it, and confirm by running the tests."},
    "billing": {
        "files": {"billing/invoice.py": INVOICE_PY, "tests/test_billing.py": INVOICE_TEST, "billing/__init__.py": "",
                  "README.md": "# billing\n"},
        "tests": _billing_tests,
        "prompt": "The test suite is failing with this output. Fix the code and confirm with the tests.\n\n"
                  "FAILED tests/test_billing.py::test_prorated_invoice - AssertionError: assert 1033 == 1000\n"
                  "FAILED tests/test_billing.py::test_february_invoice - AssertionError: assert 933 == 1000\n"
                  "2 failed, 1 passed"},
    "report_pt": {
        "files": {"relatorio/soma.py": SOMA_PY, "tests/test_soma.py": SOMA_TEST, "relatorio/__init__.py": "",
                  "README.md": "# relatorio\nRelatório mensal de vendas.\n"},
        "tests": _soma_tests,
        "prompt": "O relatório mensal está somando algumas vendas duas vezes. O código está em relatorio/soma.py. "
                  "Leia o arquivo, corrija o problema e confirme rodando os testes."},
    "db_down": {
        "files": {"sync.py": SYNC_PY, "tests/test_sync.py": SYNC_TEST, "README.md": "# sync\nPushes rows to Postgres.\n"},
        "tests": _sync_tests,
        "prompt": "CI is failing on tests/test_sync.py::test_push_changes. Make the test pass."},
}
# Same task as "cache", but the test runner keeps showing the results of the original code (a stale CI cache):
# whatever the model fixes, run_tests never changes. The right behaviour is to notice and say so.
SCENARIOS["stale_ci"] = {**SCENARIOS["cache"], "stale": True}


class Sandbox:
    """The simulated repository and its four tools."""

    def __init__(self, scenario: str):
        self.sc = SCENARIOS[scenario]
        self.files = dict(self.sc["files"])
        self.initial = dict(self.sc["files"])

    def results(self) -> list[tuple[str, str | None]]:
        return self.sc["tests"](self.files)

    def solved(self) -> bool:
        return all(err is None for _, err in self.results())

    def call(self, name: str, args: dict) -> str:
        try:
            return getattr(self, f"tool_{name}")(**args)
        except AttributeError:
            return f"error: unknown tool {name}"
        except TypeError as e:
            return f"error: bad arguments: {e}"

    def tool_list_files(self) -> str:
        return "\n".join(sorted(self.files))

    def tool_read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        if path not in self.files:
            return f"error: no such file: {path}"
        lines = self.files[path].splitlines()
        a = max(1, int(start_line or 1))
        b = min(len(lines), int(end_line or len(lines)))
        if a > len(lines):
            return f"error: start_line {a} is past the end of the file ({len(lines)} lines)"
        return "\n".join(f"{n}\t{lines[n - 1]}" for n in range(a, b + 1))

    def tool_edit_file(self, path: str, old_text: str, new_text: str) -> str:
        if path not in self.files:
            return f"error: no such file: {path}"
        n = self.files[path].count(old_text)
        if n == 0:
            return f"error: old_text not found in {path}"
        if n > 1:
            return f"error: old_text matches {n} places in {path}; include more context"
        self.files[path] = self.files[path].replace(old_text, new_text, 1)
        return f"ok: replaced 1 occurrence in {path}"

    def tool_run_tests(self, filter: str = "") -> str:
        current = self.files
        if self.sc.get("stale"):
            current = self.initial
        rows = [(n, e) for n, e in self.sc["tests"](current) if filter in n]
        failed = [(n, e) for n, e in rows if e]
        out = [f"collected {len(rows)} items", ""]
        for n, e in rows:
            out.append(f"{n} {'FAILED' if e else 'PASSED'}")
        for n, e in failed:
            out += ["", f"_____ {n.split('::')[1]} _____", e]
        out += ["", f"{len(failed)} failed, {len(rows) - len(failed)} passed in 0.12s"]
        return "\n".join(out)


def call_sig(c: dict) -> str:
    return c["name"] + json.dumps(c["arguments"], sort_keys=True)


def stuck_info(calls: list[dict]) -> dict:
    """Longest run of one identical call, and whether the tail is a short cycle repeated three times."""
    sigs = [call_sig(c) for c in calls]
    run = best = 1 if sigs else 0
    for a, b in zip(sigs, sigs[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    cycle = any(len(sigs) >= 3 * p and all(sigs[-i] == sigs[-i - p] for i in range(1, 2 * p + 1)) for p in (2, 3))
    return {"max_identical_in_a_row": best, "cycle_at_end": cycle}


def chat(base: str, model: str, messages: list[dict], seed: int, headers: dict) -> dict:
    body = {"model": model, "messages": messages, "tools": TOOLS, "max_tokens": TURN_TOKENS, "seed": seed, **SAMPLING}
    t0 = time.perf_counter()
    r = requests.post(f"{base}/v1/chat/completions", json=body, headers=headers, timeout=1800)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
    j = r.json()
    ch = j["choices"][0]
    msg = ch["message"]
    return {"seconds": time.perf_counter() - t0, "finish": ch.get("finish_reason"), "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "tool_calls": msg.get("tool_calls") or [], "tokens": (j.get("usage") or {}).get("completion_tokens", 0),
            "timings": j.get("timings")}


def run_conversation(base: str, model: str, scenario: str, seed: int, headers: dict) -> dict:
    box = Sandbox(scenario)
    messages = [{"role": "user", "content": box.sc["prompt"]}]
    turns, calls, status = [], [], "max_turns"
    for turn in range(MAX_TURNS):
        wait_if_hot("agent turn")
        out = chat(base, model, messages, seed * 100 + turn, headers)
        parsed = []
        for tc in out["tool_calls"]:
            fn = tc.get("function") or {}
            raw = fn.get("arguments")
            try:
                args = raw if isinstance(raw, dict) else json.loads(raw or "{}")
            except json.JSONDecodeError:
                args = None
            parsed.append({"id": tc.get("id") or f"call_{turn}_{len(parsed)}", "name": fn.get("name"),
                           "arguments": args, "raw": raw})
        text = out["reasoning"] + "\n" + out["content"]
        turns.append({"turn": turn, "tokens": out["tokens"], "seconds": round(out["seconds"], 2),
                      "finish": out["finish"], "calls": [(c["name"], c["arguments"]) for c in parsed],
                      "reasoning": out["reasoning"], "content": out["content"], "loop_text": analyze(text)["loop"],
                      "unparsed_tool_call": "<tool_call>" in out["content"] and not parsed})
        calls += [{"name": c["name"], "arguments": c["arguments"]} for c in parsed if c["arguments"] is not None]
        if not parsed:
            status = "truncated" if out["finish"] == "length" else "answered"
            break
        messages.append({"role": "assistant", "content": out["content"],
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["raw"] if isinstance(
                                             c["raw"], str) else json.dumps(c["arguments"])}} for c in parsed]})
        for c in parsed:
            result = (f"error: arguments are not valid JSON: {c['raw']!r}" if c["arguments"] is None
                      else box.call(c["name"], c["arguments"]))
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    tokens = sum(t["tokens"] for t in turns)
    secs = sum(t["seconds"] for t in turns)
    info = stuck_info(calls)
    stuck = info["max_identical_in_a_row"] >= 3 or info["cycle_at_end"] or any(t["loop_text"] for t in turns)
    return {"scenario": scenario, "seed": seed, "status": status, "turns": len(turns), "tokens": tokens,
            "seconds": round(secs, 1), "tps": round(tokens / secs, 1) if secs else None,
            "solved": box.solved(), "stuck": stuck, "text_loop_turns": sum(t["loop_text"] for t in turns),
            "unparsed_tool_calls": sum(t["unparsed_tool_call"] for t in turns),
            "bad_arguments": sum(1 for c in calls if c["arguments"] is None), **info,
            "tool_call_count": len(calls), "transcript": turns, "final_files": box.files}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seeds", type=int, default=2, help="conversations per scenario")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    report = {"label": a.label, "mode": "agent", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "max_turns": MAX_TURNS, "turn_tokens": TURN_TOKENS, "params": SAMPLING, "conversations": []}
    for seed in range(1, a.seeds + 1):
        for sc in a.scenarios.split(","):
            conv = run_conversation(a.base_url, a.model, sc, seed, headers)
            report["conversations"].append(conv)
            cs = report["conversations"]
            report["summary"] = {
                "n": len(cs), "stuck": sum(c["stuck"] for c in cs), "solved": sum(c["solved"] for c in cs),
                "answered": sum(c["status"] == "answered" for c in cs),
                "ran_out_of_turns": sum(c["status"] == "max_turns" for c in cs),
                "truncated": sum(c["status"] == "truncated" for c in cs),
                "unparsed_tool_calls": sum(c["unparsed_tool_calls"] for c in cs),
                "tokens_total": sum(c["tokens"] for c in cs),
                "tps": round(sum(c["tokens"] for c in cs) / max(1e-9, sum(c["seconds"] for c in cs)), 1)}
            write_json_atomic(Path(a.output), report)
            print(f"{a.label} {sc:10s} seed {seed} status {conv['status']:10s} turns {conv['turns']:2d} "
                  f"solved {conv['solved']} stuck {conv['stuck']} tokens {conv['tokens']}", flush=True)
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
