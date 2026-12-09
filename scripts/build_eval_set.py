"""Build the fixed evaluation prompt set (token ids) from the held-out *test* split of a corpus tag.

Composition (default 100): chat 40, code 30, text-continuation 30 (en web, en wiki, pt). Documents that appeared in
any listed training store (e.g. the pilot-1 corpus) are excluded so earlier models are not evaluated on seen text.
Prompts are token arrays so the HF path and llama.cpp see byte-identical inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import TokenStore  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402

PLAN = [("chat", 40), ("code", 30), ("en_web", 10), ("en_wiki", 10), ("pt", 10)]


def main() -> None:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--tag", default="p2")
    ap.add_argument("--exclude-train-tag", action="append", default=["pilot"])
    ap.add_argument("--max-prompt", type=int, default=768)
    ap.add_argument("--text-prompt", type=int, default=256)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = config_from_args(a)
    proc = cfg.paths.datasets / "processed"
    seen: set[str] = set()
    for t in a.exclude_train_tag:
        p = proc / t / "train.npz"
        if p.exists():
            seen |= {d.split("#")[0] for d in TokenStore.load(p).doc_ids}
    store = TokenStore.load(proc / a.tag / "test.npz")
    rng = np.random.default_rng(2024)
    prompts, excluded = [], 0
    for domain, n in PLAN:
        idx = [i for i in range(len(store)) if store.domains[int(store.domain_idx[i])] == domain]
        rng.shuffle(idx)
        got = 0
        for i in idx:
            ex = store[i]
            if ex.doc_id in seen:
                excluded += 1
                continue
            if ex.kind == "chat":
                if ex.min_prefix > a.max_prompt or len(ex.ids) < ex.min_prefix + 64:
                    continue
                ids = ex.ids[: ex.min_prefix]
            else:
                if len(ex.ids) < a.text_prompt + 64:
                    continue
                ids = ex.ids[: a.text_prompt]
            prompts.append({"domain": domain, "doc_id": ex.doc_id, "ids": [int(x) for x in ids]})
            got += 1
            if got == n:
                break
        if got < n:
            print(f"WARNING: only {got}/{n} prompts for {domain}")
    out = Path(a.out) if a.out else cfg.paths.datasets / "eval" / "eval_prompts.json"
    meta = {"source_tag": a.tag, "excluded_seen_docs": excluded, "plan": PLAN, "n": len(prompts),
            "sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest(), "prompts": prompts}
    write_json_atomic(out, meta)
    from collections import Counter
    print(out, len(prompts), Counter(p["domain"] for p in prompts), "excluded", excluded,
          "mean prompt len", np.mean([len(p["ids"]) for p in prompts]))


if __name__ == "__main__":
    main()
