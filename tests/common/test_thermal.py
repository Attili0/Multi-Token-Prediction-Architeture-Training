"""Thermal gate: hysteresis, fail-closed behaviour on missing/stale data."""
import json

import pytest

from gemma4_mtp.thermal import ThermalGate, ThermalLimits, evaluate


def _status(path, clock, mem=(60, 60), core=(60, 60), ts=None):
    path.write_text(json.dumps({"ts": clock.t if ts is None else ts,
                                "gpus": {str(i): {"mem_c": m, "core_c": c} for i, (m, c) in enumerate(zip(mem, core))}}))


@pytest.fixture(autouse=True)
def _enforce(monkeypatch):
    monkeypatch.setenv("GEMMA4_THERMAL", "enforce")


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t
    def sleep(self, s): self.t += s


def test_cool_passes(tmp_path):
    c, p = Clock(), tmp_path / "s.json"; _status(p, c)
    g = ThermalGate(ThermalLimits(), p, c.sleep, c)
    assert g.wait_if_hot() == 0.0 and g.pauses == 0


def test_hysteresis_pause_and_resume(tmp_path):
    c, p = Clock(), tmp_path / "s.json"; _status(p, c, mem=(60, 101))
    steps = []

    def sleep(s):
        c.sleep(s); steps.append(c.t)
        # cools to 95 (still above the 92 resume limit), then to 90
        _status(p, c, mem=(60, 95 if len(steps) < 3 else 90))
    g = ThermalGate(ThermalLimits(poll_s=10), p, sleep, c)
    waited = g.wait_if_hot("t")
    assert g.pauses == 1 and waited >= 30 and len(steps) == 3


def test_missing_and_stale_block(tmp_path):
    lim = ThermalLimits()
    assert evaluate({"error": "x"}, lim, False)[0]
    assert evaluate({"age_s": 500.0, "gpus": {"0": {"mem_c": 50, "core_c": 50}}}, lim, False)[0]
    assert evaluate({"age_s": 1.0, "gpus": {"0": {"mem_c": None, "core_c": 50}}}, lim, False)[0]  # no memory sensor
    assert not evaluate({"age_s": 1.0, "gpus": {"0": {"mem_c": 70, "core_c": 60}}}, lim, False)[0]


def test_core_limit(tmp_path):
    assert evaluate({"age_s": 1.0, "gpus": {"0": {"mem_c": 70, "core_c": 86}}}, ThermalLimits(), False)[0]


def test_off_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMMA4_THERMAL", "off")
    g = ThermalGate(path=tmp_path / "nope.json")
    assert g.wait_if_hot() == 0.0
