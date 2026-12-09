"""Thermal safety gate (model-agnostic; shared by every MTP project in this environment).

RTX 3090 GDDR6X junction temperature is not readable from inside the Linux container (NVML reports N/A), so a
Windows-side guard (``scripts/dev/thermal_guard.ps1``) samples it and writes ``$GEMMA4_MTP_ROOT/thermal/status.json``.
Long-running loops call :func:`wait_if_hot` between work units; it blocks while any GPU is above the pause threshold
and resumes only once every GPU fell below the (lower) resume threshold (hysteresis).

Fail-closed: if the status file is missing or stale the gate also blocks (the guard may not be running), because
running unmonitored is exactly the situation to avoid. Set ``GEMMA4_THERMAL=off`` to disable, ``warn`` to only log.

Env overrides: GEMMA4_THERMAL_MEM_PAUSE_C (100), _MEM_RESUME_C (92), _CORE_PAUSE_C (85), _CORE_RESUME_C (78),
_STALE_S (60), _POLL_S (10).
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path


def _f(name: str, default: float) -> float:
    return float(os.environ.get(f"GEMMA4_THERMAL_{name}", default))


@dataclass
class ThermalLimits:
    mem_pause: float = 100.0   # GDDR6X Tj max is 110 C; throttling starts near it
    mem_resume: float = 92.0
    core_pause: float = 85.0
    core_resume: float = 78.0
    stale_s: float = 60.0
    poll_s: float = 10.0

    @classmethod
    def from_env(cls) -> ThermalLimits:
        return cls(_f("MEM_PAUSE_C", 100), _f("MEM_RESUME_C", 92), _f("CORE_PAUSE_C", 85), _f("CORE_RESUME_C", 78),
                   _f("STALE_S", 60), _f("POLL_S", 10))


def status_path() -> Path:
    return Path(os.environ.get("GEMMA4_MTP_ROOT", "/data/gemma4-12b")) / "thermal" / "status.json"


def read_status(path: Path | None = None, now: float | None = None) -> dict:
    """Return ``{"age_s", "gpus": {index: {"mem_c", "core_c"}}}`` or ``{"error": ...}``."""
    p = path or status_path()
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        return {"error": f"status file unreadable: {e}"}
    return {"age_s": (now if now is not None else time.time()) - float(d.get("ts", 0)), "gpus": d.get("gpus", {})}


def evaluate(status: dict, lim: ThermalLimits, paused: bool) -> tuple[bool, str]:
    """Decide (should_block, reason). ``paused`` = currently blocked (selects the resume threshold)."""
    if "error" in status:
        return True, status["error"]
    if status["age_s"] > lim.stale_s:
        return True, f"thermal guard not updating (last sample {status['age_s']:.0f}s ago)"
    if not status["gpus"]:
        return True, "thermal guard reports no GPU"
    worst_mem = worst_core = float("-inf")
    for g in status["gpus"].values():
        worst_mem = max(worst_mem, float(g.get("mem_c") if g.get("mem_c") is not None else float("inf")))
        worst_core = max(worst_core, float(g.get("core_c") if g.get("core_c") is not None else float("-inf")))
    mem_lim = lim.mem_resume if paused else lim.mem_pause
    core_lim = lim.core_resume if paused else lim.core_pause
    if worst_mem >= mem_lim:
        return True, f"memory junction {worst_mem:.0f} C (limit {mem_lim:.0f})"
    if worst_core >= core_lim:
        return True, f"GPU core {worst_core:.0f} C (limit {core_lim:.0f})"
    return False, ""


class ThermalGate:
    def __init__(self, limits: ThermalLimits | None = None, path: Path | None = None, sleep=time.sleep, clock=time.time):
        self.limits = limits or ThermalLimits.from_env()
        self.path, self._sleep, self._clock = path, sleep, clock
        self.mode = os.environ.get("GEMMA4_THERMAL", "enforce").lower()
        self.total_paused_s = 0.0
        self.pauses = 0
        self._last_check = float("-inf")
        self._lock = threading.Lock()  # threads wait together; one logs, the rest queue behind the lock

    def wait_if_hot(self, tag: str = "") -> float:
        """Block while unsafe; returns seconds spent waiting. Cheap when cool (rechecks at most every ``poll_s``)."""
        if self.mode == "off":
            return 0.0
        with self._lock:
            return self._wait(tag)

    def _wait(self, tag: str) -> float:
        now = self._clock()
        if now - self._last_check < self.limits.poll_s:
            return 0.0
        self._last_check = now
        block, why = evaluate(read_status(self.path, now), self.limits, False)
        if not block:
            return 0.0
        if self.mode == "warn":
            print(f"[thermal] WARNING {tag}: {why}", flush=True)
            return 0.0
        t0, last_log = self._clock(), float("-inf")
        self.pauses += 1
        print(f"[thermal] PAUSE {tag}: {why}", flush=True)
        while block:
            self._sleep(self.limits.poll_s)
            block, why = evaluate(read_status(self.path, self._clock()), self.limits, True)
            if block and self._clock() - last_log > 60:
                last_log = self._clock()
                print(f"[thermal] still paused: {why}", flush=True)
        waited = self._clock() - t0
        self.total_paused_s += waited
        self._last_check = self._clock()
        print(f"[thermal] RESUME {tag} after {waited:.0f}s", flush=True)
        return waited


_GATE: ThermalGate | None = None


def wait_if_hot(tag: str = "") -> float:
    """Module-level convenience (one shared gate per process)."""
    global _GATE
    if _GATE is None:
        _GATE = ThermalGate()
    return _GATE.wait_if_hot(tag)
