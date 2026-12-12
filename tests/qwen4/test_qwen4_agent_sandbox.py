import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "qwen4"))

from agent_bench import SCENARIOS, Sandbox, stuck_info  # noqa: E402


def test_every_scenario_starts_unsolved_except_nothing_is_preapplied():
    for name in SCENARIOS:
        assert not Sandbox(name).solved(), name


def test_cache_needs_both_fixes():
    box = Sandbox("cache")
    assert "TypeError" in box.call("run_tests", {})
    box.call("edit_file", {"path": "cache.py", "old_text": "(value, time.time)", "new_text": "(value, time.time())"})
    assert "assert 1 is None" in box.call("run_tests", {})
    box.call("edit_file", {"path": "cache.py", "old_text": "            del self.data[key]\n",
                           "new_text": "            del self.data[key]\n            return None\n"})
    assert box.solved()
    assert "0 failed, 3 passed" in box.call("run_tests", {})


def test_billing_and_report_fixes():
    b = Sandbox("billing")
    b.call("edit_file", {"path": "billing/invoice.py", "old_text": "days_used / 30)", "new_text": "days_used / days_in_month)"})
    assert b.solved()
    r = Sandbox("report_pt")
    r.call("edit_file", {"path": "relatorio/soma.py",
                         "old_text": '        if v["valor"] > 1000:\n            total += v["valor"]\n', "new_text": ""})
    assert r.solved()


def test_db_down_fails_for_environment_reasons():
    box = Sandbox("db_down")
    assert "Connection timed out" in box.call("run_tests", {"filter": "push"})
    assert "1 failed, 0 passed" in box.call("run_tests", {"filter": "push"})
    box.call("edit_file", {"path": "tests/test_sync.py", "old_text": "from sync import",
                           "new_text": "from unittest.mock import patch  # mocks psycopg2.connect\nfrom sync import"})
    assert box.solved()


def test_tool_errors_and_ranges():
    box = Sandbox("cache")
    assert box.call("read_file", {"path": "nope.py"}).startswith("error: no such file")
    assert box.call("read_file", {"path": "cache.py", "start_line": 11, "end_line": 12}).count("\n") == 1
    assert "not found" in box.call("edit_file", {"path": "cache.py", "old_text": "zzz", "new_text": "y"})
    assert "matches" in box.call("edit_file", {"path": "cache.py", "old_text": "self", "new_text": "y"})
    assert box.call("frobnicate", {}).startswith("error: unknown tool")
    assert box.call("read_file", {}).startswith("error: bad arguments")


def test_stuck_detection():
    a = {"name": "run_tests", "arguments": {}}
    b = {"name": "read_file", "arguments": {"path": "x"}}
    assert stuck_info([a, a, a])["max_identical_in_a_row"] == 3
    assert stuck_info([a, b, a, b, a, b])["cycle_at_end"]
    assert not stuck_info([a, b, {"name": "edit_file", "arguments": {"path": "x"}}, a])["cycle_at_end"]
    assert stuck_info([])["max_identical_in_a_row"] == 0


def test_stale_ci_never_shows_the_fix():
    box = Sandbox("stale_ci")
    box.call("edit_file", {"path": "cache.py", "old_text": "(value, time.time)", "new_text": "(value, time.time())"})
    box.call("edit_file", {"path": "cache.py", "old_text": "            del self.data[key]\n",
                           "new_text": "            del self.data[key]\n            return None\n"})
    assert box.solved()  # the code is fixed ...
    assert "TypeError" in box.call("run_tests", {})  # ... but the runner still reports the old failure
