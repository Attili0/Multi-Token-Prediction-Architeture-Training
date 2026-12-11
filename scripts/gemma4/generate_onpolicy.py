"""Generate on-policy continuations with the *production* target (TrevorJS Q8_0 in llama.cpp, greedy by default).

Greedy acceptance depends on the assistant matching the target's argmax along the target's own greedy path, so
this is the distribution the draft model meets at inference. One llama-server per GPU, several slots each.
Output: processed/<out_tag>/onpolicy_{train,val}.npz (kind='chat': prompt = min_prefix tokens, rest generated).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import requests  # noqa: E402
from bench_e2e import start_server  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import Example, TokenStore  # noqa: E402
from gemma4_mtp.thermal import wait_if_hot  # noqa: E402

QUOTAS = {"train": {"chat": 1600, "code": 1600, "en_web": 500, "en_wiki": 250, "pt": 250},
          "val": {"chat": 50, "code": 50, "en_web": 20, "en_wiki": 15, "pt": 15}}


def pick(store: TokenStore, quota: dict[str, int], text_prompt: int, max_prompt: int, seed: int,
         exclude: set[str]) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for dom, n in quota.items():
        idx = [i for i in range(len(store)) if store.domains[int(store.domain_idx[i])] == dom]
        rng.shuffle(idx)
        got = 0
        for i in idx:
            ex = store[i]
            if ex.doc_id in exclude:
                continue
            if ex.kind == "chat":
                if ex.min_prefix > max_prompt:
                    continue
                ids = ex.ids[: ex.min_prefix]
            else:
                if len(ex.ids) < text_prompt + 64:
                    continue
                ids = ex.ids[:text_prompt]
            out.append({"domain": dom, "doc_id": ex.doc_id, "ids": [int(x) for x in ids]})
            got += 1
            if got == n:
                break
    return out


def run(ports: list[int], jobs: list[dict], n_predict: int, temperature: float, slots: int) -> list[dict]:
    def one(k: int) -> dict:
        port = ports[k % len(ports)]
        body = {"prompt": jobs[k]["ids"], "n_predict": n_predict, "temperature": temperature, "top_k": 1 if temperature == 0 else 64,
                "top_p": 1.0 if temperature == 0 else 0.95, "seed": 1000 + k, "cache_prompt": True, "return_tokens": True}
        for attempt in range(3):
            wait_if_hot(f"gen job {k}")
            try:
                r = requests.post(f"http://127.0.0.1:{port}/completion", json=body, timeout=1800)
                r.raise_for_status()
                return {**jobs[k], "gen": r.json()["tokens"]}
            except requests.RequestException:
                time.sleep(2)
        return {**jobs[k], "gen": []}
    res: list[dict] = [None] * len(jobs)  # type: ignore[list-item]
    t0, done = time.time(), 0
    with cf.ThreadPoolExecutor(max_workers=len(ports) * slots) as ex:
        futs = {ex.submit(one, k): k for k in range(len(jobs))}
        for f in cf.as_completed(futs):
            res[futs[f]] = f.result(); done += 1
            if done % 100 == 0:
                print(f"{done}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(); add_config_args(ap)
    ap.add_argument("--tag", default="p2"); ap.add_argument("--out-tag", default="p2")
    ap.add_argument("--n-predict", type=int, default=256); ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--slots", type=int, default=4); ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--suffix", default="greedy")
    ap.add_argument("--quota-scale", type=float, default=1.0)
    ap.add_argument("--prompts-file", default=None, help="JSON {prompts:[{domain,doc_id,ids}]}: generate for these prompts only (split name = --suffix)")
    a = ap.parse_args(); cfg = config_from_args(a)
    proc = cfg.paths.datasets / "processed"
    eval_ids = {p["doc_id"] for p in json.loads((cfg.paths.datasets / "eval" / "eval_prompts.json").read_text())["prompts"]}
    server = cfg.paths.llama_cpp / "build" / "bin" / "llama-server"
    target = cfg.paths.target_q8_gguf_dir / cfg.models.target_gguf_file
    gpus = a.gpus.split(","); ports = [8100 + int(g) for g in gpus]
    ctx = (768 + a.n_predict + 64) * a.slots
    procs = []
    try:
        for g, port in zip(gpus, ports, strict=True):
            env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = g
            procs.append(start_server(server, target, ctx, None, 4, port, env, np_slots=a.slots))
        if a.prompts_file:
            jobs = json.loads(Path(a.prompts_file).read_text())["prompts"]
            print("prompts-file", len(jobs), flush=True)
            res = run(ports, jobs, a.n_predict, a.temperature, a.slots)
            exs = [Example(np.asarray(r["ids"] + r["gen"], dtype=np.int32), len(r["ids"]), r["domain"], "chat",
                           r["doc_id"] + "#onp") for r in res if len(r["gen"]) >= 8]
            meta = TokenStore.build(exs).save(proc / a.out_tag / f"onpolicy_{a.suffix}_train.npz")
            print("custom", meta, "gen tokens", sum(len(r["gen"]) for r in res), flush=True)
            return
        for split in ("train", "val"):
            store = TokenStore.load(proc / a.tag / f"{split}.npz")
            quota = {k: max(1, int(v * a.quota_scale)) for k, v in QUOTAS[split].items()}
            jobs = pick(store, quota, 128, 768, seed=7 if split == "train" else 8, exclude=eval_ids)
            print(split, len(jobs), "prompts", flush=True)
            res = run(ports, jobs, a.n_predict, a.temperature, a.slots)
            exs = [Example(np.asarray(r["ids"] + r["gen"], dtype=np.int32), len(r["ids"]), r["domain"], "chat",
                           r["doc_id"] + "#onp") for r in res if len(r["gen"]) >= 8]
            st = TokenStore.build(exs)
            meta = st.save(proc / a.out_tag / f"onpolicy_{a.suffix}_{split}.npz")
            print(split, meta, "gen tokens", sum(len(r["gen"]) for r in res), flush=True)
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
