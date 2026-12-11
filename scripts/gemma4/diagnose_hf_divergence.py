"""Second engine (Hugging Face Transformers) version of diagnose_llamacpp_divergence.py.

Same prompts, greedy decoding; --target-8bit uses Transformers' own 8-bit format (bitsandbytes), otherwise BF16:

  base    plain generation, SDPA attention (reference)
  mtp     official assisted generation with the MTP assistant, fixed number of draft tokens
  eager   control without speculation that only changes the numerical path (eager attention)

Reports speed, draft acceptance and the same divergence statistics as the llama.cpp script.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnose_llamacpp_divergence import compare  # noqa: E402

from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.hf_generation_adapter import SpecStats, count_acceptance  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.model_loader import load_assistant, load_target  # noqa: E402
from gemma4_mtp.thermal import wait_if_hot  # noqa: E402


@torch.no_grad()
def run_one(target, ids: torch.Tensor, n_new: int, assistant) -> dict:
    kw = dict(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n_new, do_sample=False,
              output_scores=True, return_dict_in_generate=True)
    if assistant is not None:
        kw["assistant_model"] = assistant
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = target.generate(**kw)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    tokens = out.sequences[0, ids.shape[1]:].tolist()
    top = []
    for s in out.scores[: len(tokens)]:
        v, i = torch.log_softmax(s[0].float(), dim=-1).topk(10)
        top.append(dict(zip(i.tolist(), v.tolist())))
    return {"tokens": tokens, "top": top, "seconds": seconds}


def main() -> None:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--assistant", required=True, help="assistant safetensors directory")
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--draft-n", type=int, default=4)
    ap.add_argument("--output", required=True)
    ap.add_argument("--target-8bit", action="store_true", help="load the target with bitsandbytes 8-bit")
    a = ap.parse_args()
    cfg = config_from_args(a)
    pf = Path(a.prompts) if a.prompts else cfg.paths.datasets / "eval" / "eval_prompts.json"
    prompts = json.loads(pf.read_text(encoding="utf-8"))["prompts"][: a.n_prompts]
    target = load_target(cfg, load_in_8bit=a.target_8bit)
    precision = "bitsandbytes-8bit" if a.target_8bit else "bf16"
    print("target precision:", precision, flush=True)
    assistant = load_assistant(cfg, path=a.assistant, train=False, dtype="bfloat16")
    g = assistant.generation_config
    g.num_assistant_tokens = a.draft_n
    g.num_assistant_tokens_schedule = "constant"  # like llama.cpp --spec-draft-n-max, no early stop
    g.assistant_confidence_threshold = 0.0
    dev = target.get_input_embeddings().weight.device
    tensors = [torch.tensor(p["ids"], device=dev)[None] for p in prompts]
    run_one(target, tensors[0], 16, None)  # warm-up
    run_one(target, tensors[0], 16, assistant)

    report: dict = {"engine": "transformers", "prompts": len(prompts), "draft_n": a.draft_n,
                    "assistant": a.assistant, "target_precision": precision, "modes": {}, "vs_base": {}}
    runs: dict[str, list[dict]] = {}
    stats = SpecStats()
    for mode in ("base", "mtp", "eager"):
        if mode == "eager":
            target.set_attn_implementation("eager")
        rows = []
        with count_acceptance(stats):  # only assisted generation feeds the counters
            for ids in tensors:
                wait_if_hot("hf prompt")
                rows.append(run_one(target, ids, a.out_len, assistant if mode == "mtp" else None))
        runs[mode] = rows
        total_tokens = sum(len(r["tokens"]) for r in rows)
        report["modes"][mode] = {"tokens_per_second": total_tokens / sum(r["seconds"] for r in rows),
                                 "seconds_per_prompt": [r["seconds"] for r in rows],
                                 "n_tokens_per_prompt": [len(r["tokens"]) for r in rows]}
        if mode == "mtp":
            report["modes"][mode]["acceptance"] = stats.as_dict()
        if mode != "base":
            report["vs_base"][mode] = compare(runs["base"], rows)
            print(mode, json.dumps({k: v for k, v in report["vs_base"][mode].items() if k != "gaps_at_divergence"}),
                  flush=True)
        print(mode, "tok/s", round(report["modes"][mode]["tokens_per_second"], 2),
              stats.as_dict() if mode == "mtp" else "", flush=True)
        write_json_atomic(Path(a.output), report)
    write_json_atomic(Path(a.output).with_suffix(".runs.json"), runs)
    print(a.output)


if __name__ == "__main__":
    main()
