"""End-to-end llama.cpp benchmark on a fixed token-array prompt set (see build_eval_set.py).

One llama-server per variant (TrevorJS Q8_0 target, optional MTP draft), greedy decoding, per-prompt records
(tokens, tok/s, TTFT, drafted/accepted counts) so variants can be compared with paired statistics.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.thermal import wait_if_hot  # noqa: E402


class VramSampler(threading.Thread):
    def __init__(self, gpu: str | None):
        super().__init__(daemon=True)
        self.gpu, self.peak, self.stop_ev = gpu, {}, threading.Event()

    def run(self):
        while not self.stop_ev.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            for line in out.strip().splitlines():
                i, m = (int(x) for x in line.split(","))
                self.peak[i] = max(self.peak.get(i, 0), m)
            time.sleep(0.25)


def start_server(server: Path, model: Path, ctx: int, draft: Path | None, n_max: int, port: int, env: dict,
                 np_slots: int = 1, extra: list[str] | None = None) -> subprocess.Popen:
    cmd = [str(server), "-m", str(model), "-ngl", "999", "-fa", "on", "-c", str(ctx), "--port", str(port),
           "--host", "127.0.0.1", "--parallel", str(np_slots)]
    if draft is not None:
        cmd += ["--model-draft", str(draft), "--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_max)]
    cmd += extra or []  # later flags override earlier ones
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, env=env)
    for _ in range(900):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return proc
        except requests.RequestException:
            pass
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited during startup")
        time.sleep(1)
    proc.kill()
    raise TimeoutError("llama-server did not become healthy")


def complete(port: int, ids: list[int], n_predict: int) -> dict:
    r = requests.post(f"http://127.0.0.1:{port}/completion", timeout=1800, json={
        "prompt": ids, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 1,
        "cache_prompt": False, "return_tokens": True})
    r.raise_for_status()
    return r.json()


def main() -> None:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--prompts", default=None, help="eval_prompts.json (default datasets/eval/eval_prompts.json)")
    ap.add_argument("--variant", action="append", required=True, help="name=path-to-mtp-gguf | name=none")
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--draft-n-max", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for the server (default: all)")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--output", required=True)
    ap.add_argument("--target", default=None, help="target GGUF (default: the TrevorJS Q8_0); only for reference controls")
    a = ap.parse_args()
    cfg = config_from_args(a)
    server = cfg.paths.llama_cpp / "build" / "bin" / "llama-server"
    target = Path(a.target) if a.target else cfg.paths.target_q8_gguf_dir / cfg.models.target_gguf_file
    pf = Path(a.prompts) if a.prompts else cfg.paths.datasets / "eval" / "eval_prompts.json"
    pdoc = json.loads(pf.read_text(encoding="utf-8"))
    prompts = pdoc["prompts"]
    env = dict(os.environ)
    if a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = a.gpu
    ctx = max(len(p["ids"]) for p in prompts) + a.out_len + 64
    res: dict = {"prompt_set_sha256": pdoc["sha256"], "out_len": a.out_len, "draft_n_max": a.draft_n_max,
                 "gpu": a.gpu, "target": str(target), "variants": {}}
    for spec in a.variant:
        name, path = spec.split("=", 1)
        draft = None if path == "none" else Path(path)
        sampler = VramSampler(a.gpu); sampler.start()
        proc = start_server(server, target, ctx, draft, a.draft_n_max, a.port, env)
        try:
            for p in prompts[: a.warmup]:
                complete(a.port, p["ids"], 16)
            rows = []
            for p in prompts:
                wait_if_hot("bench prompt")
                j = complete(a.port, p["ids"], a.out_len)
                t = j.get("timings", {})
                rows.append({"domain": p["domain"], "doc_id": p["doc_id"], "tokens": j.get("tokens"),
                             "tps": t.get("predicted_per_second"), "ttft_ms": t.get("prompt_ms"),
                             "itl_ms": t.get("predicted_per_token_ms"), "n_gen": t.get("predicted_n"),
                             "draft_n": t.get("draft_n") or 0, "draft_accepted": t.get("draft_n_accepted") or 0})
            res["variants"][name] = {"draft": str(draft) if draft else None, "rows": rows,
                                     "peak_vram_mib": dict(sampler.peak)}
            tps = sorted(r["tps"] for r in rows if r["tps"])
            dn = sum(r["draft_n"] for r in rows); da = sum(r["draft_accepted"] for r in rows)
            print(f"{name}: tps median {tps[len(tps)//2]:.1f}  acceptance {da/dn if dn else float('nan'):.4f}", flush=True)
        finally:
            sampler.stop_ev.set()
            proc.terminate()
            proc.wait(timeout=60)
            time.sleep(3)
        write_json_atomic(Path(a.output), res)
    print(a.output)


if __name__ == "__main__":
    main()
