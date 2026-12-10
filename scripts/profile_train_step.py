"""Load distribution / thermals of a training step, and what window batching / checkpointing change.

Primary goal (user directive): move load from the memory subsystem to the cores to lower GDDR6X temperatures; speed is
a side effect. Therefore each configuration runs SUSTAINED (``--sustain-s``) after a cooldown, while a sampler records
per GPU: SM utilisation, memory-controller utilisation, power, SM/mem clocks and the memory / hotspot / core
temperatures from the thermal guard (nvidiaInspector OCR). Configs: target forward only; legacy (window_batch=1,
checkpointing on); window_batch=8 (ckpt on / off); legacy again (drift check).

Also (quick pass, CUDA-synchronised): time per phase, and on the REAL model the gradient equivalence of batched vs
per-window, plus peak memory per GPU.

  profile_train_step.py --config configs/p2.yaml --tag p2 --n-seqs 6 --out /data/.../reports/profile_train.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import SequenceSampler, TokenStore  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.model_loader import load_assistant, load_target, to_dtype  # noqa: E402
from gemma4_mtp.teacher_forward import teacher_forward_multi  # noqa: E402
from gemma4_mtp.thermal import read_status, wait_if_hot  # noqa: E402
from gemma4_mtp.trainer import train_step_multi  # noqa: E402


def sync() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def timed(fn):
    sync(); t0 = time.perf_counter(); r = fn(); sync()
    return r, time.perf_counter() - t0


def flat_grad(asst) -> torch.Tensor:
    return torch.cat([p.grad.flatten().float().cpu() for p in asst.parameters() if p.grad is not None])


class LoadSampler(threading.Thread):
    """Every ``period`` s: nvidia-smi load/power/clocks per GPU + guard temperatures (mem / hotspot / core)."""

    Q = "index,utilization.gpu,utilization.memory,power.draw,clocks.sm,clocks.mem"

    def __init__(self, period: float = 2.0):
        super().__init__(daemon=True)
        self.period, self.rows, self.stop_ev = period, [], threading.Event()

    def run(self) -> None:
        t0 = time.time()
        while not self.stop_ev.is_set():
            out = subprocess.run(["nvidia-smi", f"--query-gpu={self.Q}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            st = read_status()
            for line in out.strip().splitlines():
                i, ug, um, pw, csm, cmem = (float(x) for x in line.split(","))
                g = (st.get("gpus") or {}).get(str(int(i)), {})
                self.rows.append({"t": time.time() - t0, "gpu": int(i), "util_sm": ug, "util_mem": um, "power_w": pw,
                                  "clk_sm": csm, "clk_mem": cmem, "mem_c": g.get("mem_c"), "hot_c": g.get("hotspot_c"),
                                  "core_c": g.get("core_c")})
            self.stop_ev.wait(self.period)

    def summary(self, skip_s: float = 20.0) -> dict:
        out: dict = {}
        for gpu in sorted({r["gpu"] for r in self.rows}):
            rs = [r for r in self.rows if r["gpu"] == gpu]
            late = [r for r in rs if r["t"] >= skip_s] or rs
            mean = lambda k, xs=late: (sum(x[k] for x in xs if x[k] is not None) / max(sum(1 for x in xs if x[k] is not None), 1))  # noqa: E731
            temps = [r["mem_c"] for r in rs if r["mem_c"] is not None]
            out[gpu] = {"util_sm": mean("util_sm"), "util_mem": mean("util_mem"), "power_w": mean("power_w"),
                        "clk_sm": mean("clk_sm"), "clk_mem": mean("clk_mem"), "core_c": mean("core_c"),
                        "mem_c_start": temps[0] if temps else None, "mem_c_end": temps[-1] if temps else None,
                        "mem_c_max": max(temps) if temps else None, "samples": len(rs)}
        return out


def wait_cooldown(max_mem_c: float, timeout_s: float) -> dict:
    """Block until both GPUs' memory temperature is <= max_mem_c (guard readings), or timeout; returns last temps."""
    t0 = time.time()
    while True:
        st = read_status()
        temps = {k: v.get("mem_c") for k, v in (st.get("gpus") or {}).items()}
        if temps and all(t is not None and t <= max_mem_c for t in temps.values()):
            return {"ok": True, "temps": temps, "waited_s": time.time() - t0}
        if time.time() - t0 > timeout_s:
            return {"ok": False, "temps": temps, "waited_s": time.time() - t0}
        time.sleep(10)


def sustained(name: str, step_fn, sustain_s: float, cool_c: float, cool_timeout: float) -> dict:
    cd = wait_cooldown(cool_c, cool_timeout)
    sampler = LoadSampler(); sampler.start()
    t0, steps, paused = time.time(), 0, 0.0
    while time.time() - t0 < sustain_s:
        paused += wait_if_hot(f"profile {name}")
        step_fn(); steps += 1
    sync(); wall = time.time() - t0
    sampler.stop_ev.set(); sampler.join()
    r = {"cooldown": cd, "steps": steps, "wall_s": wall, "paused_s": paused,
         "step_s": (wall - paused) / max(steps, 1), "load": sampler.summary()}
    print(name, json.dumps({k: v for k, v in r.items() if k != "load"}), flush=True)
    for g, v in r["load"].items():
        print(f"   gpu{g}", {k: (round(x, 1) if isinstance(x, float) else x) for k, x in v.items()}, flush=True)
    return r


def main() -> None:
    ap = argparse.ArgumentParser(); add_config_args(ap)
    ap.add_argument("--tag", default="p2"); ap.add_argument("--n-seqs", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sustain-s", type=float, default=300.0)
    ap.add_argument("--cool-mem-c", type=float, default=58.0, help="start each sustained run at/below this memory temp")
    ap.add_argument("--cool-timeout-s", type=float, default=1200.0)
    ap.add_argument("--skip-sustained", action="store_true")
    a = ap.parse_args(); cfg = config_from_args(a)
    torch.manual_seed(0)
    target = load_target(cfg)
    asst = load_assistant(cfg, dtype=cfg.training.master_weights_dtype)
    asst.train()
    emb = target.get_input_embeddings()
    store = TokenStore.load(cfg.paths.datasets / "processed" / a.tag / "train.npz")
    t = cfg.training
    autocast = to_dtype(t.dtype)
    sampler = SequenceSampler(store, t.draft_horizon, t.max_sequence_length, t.positions_per_seq, 5)
    seqs = [sampler.next()[:2] for _ in range(a.n_seqs)]
    res: dict = {"positions_per_seq": t.positions_per_seq, "max_len": t.max_sequence_length, "seq_len": [s[0].shape[1] for s in seqs]}

    # warm-up
    for ids, ts in seqs[:1]:
        teacher_forward_multi(target, ids, ts, t.draft_horizon)
    sync()
    # (A) frozen target forward
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    ta = []
    for ids, ts in seqs:
        wait_if_hot("profile A")
        _, dt = timed(lambda: teacher_forward_multi(target, ids, ts, t.draft_horizon)); ta.append(dt)
    res["target_forward_s"] = ta
    res["target_peak_gib"] = [torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())]

    # (B) assistant fwd+bwd per window_batch / checkpointing
    ref_grad = None
    for ckpt in (True, False):
        if ckpt:
            asst.gradient_checkpointing_enable()
        else:
            asst.gradient_checkpointing_disable()
        for wb in (1, 2, 4, 8):
            cfg.training.window_batch = wb
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
            times = []
            for k, (ids, ts) in enumerate(seqs):
                wait_if_hot("profile B")
                asst.zero_grad(set_to_none=True)
                _, dt = timed(lambda: train_step_multi(cfg, target, asst, ids, ts, emb, autocast, True, 1.0))
                times.append(dt)
                if k == 0:
                    g = flat_grad(asst)
                    if ref_grad is None:
                        ref_grad = g
                    else:
                        res.setdefault("grad_cosine_vs_wb1_ckpt", {})[f"ckpt={ckpt},wb={wb}"] = float(
                            torch.nn.functional.cosine_similarity(ref_grad, g, dim=0))
                        res.setdefault("grad_relnorm_diff", {})[f"ckpt={ckpt},wb={wb}"] = float((g - ref_grad).norm() / ref_grad.norm())
            # step time includes the target forward; subtract its mean for the assistant-only figure
            res.setdefault("train_step_s", {})[f"ckpt={ckpt},wb={wb}"] = {
                "mean": sum(times[1:]) / max(len(times) - 1, 1), "all": times,
                "peak_gib": [torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())]}
            print(f"ckpt={ckpt} wb={wb} mean step {res['train_step_s'][f'ckpt={ckpt},wb={wb}']['mean']:.3f}s", flush=True)
    res["target_forward_mean_s"] = sum(ta[1:]) / max(len(ta) - 1, 1)
    if not a.skip_sustained:
        cyc = [0]

        def nxt():
            cyc[0] += 1
            return seqs[cyc[0] % len(seqs)]

        def run_cfg(ckpt: bool, wb: int):
            (asst.gradient_checkpointing_enable if ckpt else asst.gradient_checkpointing_disable)()
            cfg.training.window_batch = wb

            def step():
                ids, ts = nxt()
                asst.zero_grad(set_to_none=True)
                train_step_multi(cfg, target, asst, ids, ts, emb, autocast, True, 1.0)
            return step

        def target_only():
            ids, ts = nxt()
            teacher_forward_multi(target, ids, ts, t.draft_horizon)

        res["sustained"] = {}
        plan = [("target_only", target_only), ("legacy_wb1_ckpt", run_cfg(True, 1)), ("wb8_ckpt", run_cfg(True, 8)),
                ("wb8_nockpt", run_cfg(False, 8)), ("legacy_wb1_ckpt_repeat", run_cfg(True, 1))]
        for name, fn in plan:
            res["sustained"][name] = sustained(name, fn, a.sustain_s, a.cool_mem_c, a.cool_timeout_s)
            write_json_atomic(Path(a.out), res)
    write_json_atomic(Path(a.out), res)
    print({k: v for k, v in res.items() if k != "train_step_s"})


if __name__ == "__main__":
    main()
