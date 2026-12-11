"""End-to-end llama.cpp benchmark: no-MTP vs Unsloth MTP vs adapted MTP on TrevorJS Q8_0.

Measures real end-to-end decode speed from llama-server timings (not draft speed), repeated with
warm-up; reports median/p95, acceptance (when the build reports it), TTFT, per-GPU peak VRAM, and
greedy output equivalence against the no-MTP run. Flags are validated against the build's --help.
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import TokenStore  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.tokenizer_utils import load_tokenizer  # noqa: E402

PORT = 8089


def build_prompts(cfg, tag: str, n: int, ctx_tokens: int) -> list[str]:
    tok = load_tokenizer(cfg.paths.target_bf16)
    store = TokenStore.load(cfg.paths.datasets / "processed" / tag / "test.npz")
    prompts, buf = [], []
    for i in range(len(store)):
        buf.extend(store[i].ids.tolist())
        if len(buf) >= ctx_tokens:
            prompts.append(tok.decode(buf[:ctx_tokens], skip_special_tokens=True))
            buf = []
        if len(prompts) >= n:
            break
    if len(prompts) < n:
        raise RuntimeError(f"test split too small for {n} prompts of {ctx_tokens} tokens")
    return prompts


class VramSampler(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak: dict[int, int] = {}
        self.stop_ev = threading.Event()

    def run(self) -> None:
        while not self.stop_ev.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            for line in out.strip().splitlines():
                i, m = (int(x) for x in line.split(","))
                self.peak[i] = max(self.peak.get(i, 0), m)
            time.sleep(0.25)


def check_flags(server: Path, flags: list[str]) -> None:
    help_txt = subprocess.run([str(server), "--help"], capture_output=True, text=True).stdout
    help_txt += subprocess.run([str(server), "--help"], capture_output=True, text=True).stderr
    missing = [f for f in flags if f not in help_txt]
    if missing:
        raise RuntimeError(f"llama-server build does not list flags {missing}; adjust script/build")


def start_server(server: Path, model: Path, ctx: int, draft: Path | None, n_max: int) -> subprocess.Popen:
    cmd = [str(server), "-m", str(model), "-ngl", "999", "-fa", "on", "-c", str(ctx), "--port", str(PORT),
           "--host", "127.0.0.1", "--parallel", "1"]
    if draft is not None:
        cmd += ["--model-draft", str(draft), "--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_max)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for _ in range(600):
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=1).status_code == 200:
                return proc
        except requests.RequestException:
            pass
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited:\n" + (proc.stdout.read() if proc.stdout else ""))
        time.sleep(1)
    proc.kill()
    raise TimeoutError("llama-server did not become healthy")


def complete(prompt: str, n_predict: int) -> dict:
    r = requests.post(f"http://127.0.0.1:{PORT}/completion", timeout=900, json={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 1,
        "cache_prompt": False, "return_tokens": True})
    r.raise_for_status()
    return r.json()


def p95(xs: list[float]) -> float:
    return float(np.percentile(xs, 95))


def main() -> None:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--variant", action="append", required=True, help="name=path-to-mtp-gguf | name=none")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--draft-n-max", type=int, default=4)
    ap.add_argument("--prompts", type=int, default=5)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    cfg = config_from_args(args)
    server = cfg.paths.llama_cpp / "build" / "bin" / "llama-server"
    target = cfg.paths.target_q8_gguf_dir / cfg.models.target_gguf_file
    check_flags(server, ["--model-draft", "--spec-type", "--spec-draft-n-max"])
    prompts = build_prompts(cfg, args.tag, cfg.benchmark.warmup_prompts + args.prompts, args.ctx)
    warm, meas = prompts[: cfg.benchmark.warmup_prompts], prompts[cfg.benchmark.warmup_prompts:]
    results, ref_tokens = {}, None
    for spec in args.variant:
        name, path = spec.split("=", 1)
        draft = None if path == "none" else Path(path)
        sampler = VramSampler()
        sampler.start()
        proc = start_server(server, target, args.ctx + args.out_len + 64, draft, args.draft_n_max)
        try:
            for p in warm:
                complete(p, 16)
            rows, toks = [], []
            for p in meas:
                for _ in range(cfg.benchmark.repeats):
                    j = complete(p, args.out_len)
                    t = j.get("timings", {})
                    rows.append({"tps": t.get("predicted_per_second"), "ttft_ms": t.get("prompt_ms"),
                                 "itl_ms": t.get("predicted_per_token_ms"), "draft_n": t.get("draft_n"),
                                 "draft_accepted": t.get("draft_n_accepted")})
                toks.append(j.get("tokens"))
            tps = [r["tps"] for r in rows if r["tps"]]
            dn = sum(r["draft_n"] or 0 for r in rows)
            da = sum(r["draft_accepted"] or 0 for r in rows)
            results[name] = {
                "tps_median": statistics.median(tps), "tps_mean": statistics.fmean(tps), "tps_p95": p95(tps),
                "tps_stdev": statistics.pstdev(tps),
                "ttft_ms_median": statistics.median([r["ttft_ms"] for r in rows if r["ttft_ms"]]),
                "itl_ms_median": statistics.median([r["itl_ms"] for r in rows if r["itl_ms"]]),
                "draft_acceptance": (da / dn) if dn else None, "draft_n": dn,
                "peak_vram_mib_per_gpu": dict(sampler.peak), "n_samples": len(rows),
            }
            if ref_tokens is None:
                ref_tokens = toks
                results[name]["greedy_identical_to_baseline"] = True
            else:
                results[name]["greedy_identical_to_baseline"] = toks == ref_tokens
        finally:
            sampler.stop_ev.set()
            proc.terminate()
            proc.wait(timeout=60)
            time.sleep(3)
    base = results[args.variant[0].split("=")[0]]["tps_median"]
    for r in results.values():
        r["speedup_vs_first_variant"] = r["tps_median"] / base
    out = Path(args.output) if args.output else cfg.paths.reports / f"bench_ctx{args.ctx}_out{args.out_len}.json"
    write_json_atomic(out, {"ctx": args.ctx, "out_len": args.out_len, "draft_n_max": args.draft_n_max,
                            "variants": results})
    print(out)


if __name__ == "__main__":
    main()
