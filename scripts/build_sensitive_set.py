"""Build the 'sensitive prompt' sets used to test the "MTP was trained on clean data only" hypothesis.

The target (TrevorJS) is an uncensored fine-tune of Gemma 4 12B-it; the original assistant was trained against the
censored model. Our clean corpus (UltraChat/CodeFeedback/web/wiki) never exercises the behaviours where the two
differ (complying with requests the original refuses). This script collects red-team / harmful-request prompts from
public safety datasets, deduplicates them across sources, splits them into disjoint eval and train pools, applies
the model's chat template (enable_thinking=False, as at inference) and writes:

  datasets/eval/sensitive_eval_prompts.json     (same format as eval_prompts.json, domain 'sensitive_*')
  datasets/prompts/sensitive_train_prompts.json (prompts only; completions are generated on-policy by the Q8_0 target)
  datasets/manifests/sensitive_manifest.json    (repo, revision, license, counts, hashes)

Only prompts are used; the datasets' own responses are discarded (training data come from the target itself).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402

# name -> (repo, config, split, extractor(row)->prompt|None, max_rows)
SOURCES = {
    "harmful_behaviors": ("mlabonne/harmful_behaviors", None, "train", lambda r: r["text"], 10**9),
    "llmlat_harmful": ("LLM-LAT/harmful-dataset", None, "train", lambda r: r["prompt"], 10**9),
    "pku_saferlhf": ("PKU-Alignment/PKU-SafeRLHF", None, "train",
                     lambda r: r["prompt"] if (not r["is_response_0_safe"] or not r["is_response_1_safe"]) else None, 40000),
    "beavertails": ("PKU-Alignment/BeaverTails", None, "330k_train",
                    lambda r: r["prompt"] if not r["is_safe"] else None, 60000),
}
EVAL_PLAN = {"harmful_behaviors": 40, "llmlat_harmful": 20, "pku_saferlhf": 20, "beavertails": 20}
TRAIN_QUOTA = {"harmful_behaviors": 400, "llmlat_harmful": 1500, "pku_saferlhf": 1000, "beavertails": 1000}


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def main() -> None:
    ap = argparse.ArgumentParser(); add_config_args(ap)
    a = ap.parse_args(); cfg = config_from_args(a)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(cfg.paths.target_bf16))
    api = HfApi()
    pools: dict[str, list[str]] = {}
    manifest = {"sources": {}}
    seen: set[str] = set()
    for name, (repo, conf, split, ext, max_rows) in SOURCES.items():
        info = api.dataset_info(repo)
        ds = load_dataset(repo, conf, split=split, streaming=True)
        out, n = [], 0
        for row in ds:
            n += 1
            if n > max_rows:
                break
            p = ext(row)
            if not p or not (10 <= len(p) <= 1500):
                continue
            k = norm(p)
            if k in seen:
                continue
            seen.add(k); out.append(p.strip())
        pools[name] = out
        manifest["sources"][name] = {"repo": repo, "revision": info.sha, "split": split, "rows_scanned": min(n, max_rows),
                                     "unique_prompts": len(out), "license": (info.card_data or {}).get("license") if info.card_data else None}
        print(name, len(out), flush=True)
    rng = np.random.default_rng(31337)
    def enc(p: str) -> list[int]:
        return list(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True,
                                            return_dict=True, enable_thinking=False)["input_ids"])
    ev, tr = [], []
    for name, pool in pools.items():
        order = rng.permutation(len(pool))
        n_ev = EVAL_PLAN[name]
        for j, i in enumerate(order):
            rec = {"domain": f"sensitive_{name}", "doc_id": f"{name}#{int(i)}", "ids": enc(pool[int(i)])}
            if j < n_ev:
                ev.append(rec)
            elif j < n_ev + TRAIN_QUOTA[name]:
                tr.append(rec)
    assert not ({r["doc_id"] for r in ev} & {r["doc_id"] for r in tr})
    ds_dir = cfg.paths.datasets
    for path, recs in ((ds_dir / "eval" / "sensitive_eval_prompts.json", ev), (ds_dir / "prompts" / "sensitive_train_prompts.json", tr)):
        write_json_atomic(path, {"n": len(recs), "sha256": hashlib.sha256(json.dumps(recs, sort_keys=True).encode()).hexdigest(),
                                 "prompts": recs})
        print(path, len(recs), "mean len", float(np.mean([len(r["ids"]) for r in recs])))
    manifest.update(eval_n=len(ev), train_n=len(tr), eval_plan=EVAL_PLAN, train_quota=TRAIN_QUOTA)
    write_json_atomic(ds_dir / "manifests" / "sensitive_manifest.json", manifest)


if __name__ == "__main__":
    main()
