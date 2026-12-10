"""Background sampler of GPU load and temperatures, summarised per logging interval (model-agnostic).

nvidia-smi gives SM / memory-controller utilisation and power; memory and core temperatures come from the thermal
guard's status file (the GDDR6X temperature is not exposed by NVML on the RTX 3090).
"""

from __future__ import annotations

import subprocess
import threading

from .thermal import read_status

_QUERY = "index,utilization.gpu,utilization.memory,power.draw,memory.used"


class LoadMonitor(threading.Thread):
    def __init__(self, period_s: float = 5.0):
        super().__init__(daemon=True)
        self.period_s = period_s
        self._rows: list[dict] = []
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()

    def sample(self) -> None:
        try:
            out = subprocess.run(["nvidia-smi", f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.TimeoutExpired):
            return
        temps = read_status().get("gpus") or {}
        rows = []
        for line in out.strip().splitlines():
            i, sm, mc, pw, used = (x.strip() for x in line.split(","))
            g = temps.get(i, {})
            rows.append({"gpu": int(i), "util_sm": float(sm), "util_mem": float(mc), "power_w": float(pw),
                         "vram_gib": float(used) / 1024, "mem_c": g.get("mem_c"), "core_c": g.get("core_c")})
        with self._lock:
            self._rows.extend(rows)

    def run(self) -> None:
        while not self._stop_ev.wait(self.period_s):
            self.sample()

    def stop(self) -> None:
        self._stop_ev.set()

    def pop_summary(self) -> dict:
        """Per GPU: means of load/power, mean and max temperatures since the previous call."""
        with self._lock:
            rows, self._rows = self._rows, []
        out: dict = {}
        for gpu in sorted({r["gpu"] for r in rows}):
            rs = [r for r in rows if r["gpu"] == gpu]
            d: dict = {"samples": len(rs)}
            for key in ("util_sm", "util_mem", "power_w", "vram_gib", "mem_c", "core_c"):
                vals = [r[key] for r in rs if r[key] is not None]
                d[key] = round(sum(vals) / len(vals), 1) if vals else None
            for key in ("mem_c", "core_c", "vram_gib"):
                vals = [r[key] for r in rs if r[key] is not None]
                d[f"{key}_max"] = round(max(vals), 1) if vals else None
            out[str(gpu)] = d
        return out
