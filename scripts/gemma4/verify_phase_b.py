"""Phase B on the real checkpoints: BF16 runtime, 2-GPU placement, shared-KV extraction, parity with the official
candidate generator, greedy equivalence (with vs without assistant). Writes reports/phase_b_real.json."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch  # noqa: E402

from gemma4_mtp.assistant_runner import draft_one_step, prefix_position_ids  # noqa: E402
from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.hf_generation_adapter import SpecStats, count_acceptance, generate_greedy  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.kv_capture import crop_kv, discover_kv_producers, kv_signature, validate_shared_kv  # noqa: E402
from gemma4_mtp.model_loader import (  # noqa: E402
    check_bf16_runtime, get_text_config, gpu_memory_snapshot, load_assistant, load_target, placement_report,
)
from gemma4_mtp.tokenizer_utils import load_tokenizer  # noqa: E402

PROMPTS = [
    "Explain in three sentences how a hash map handles collisions.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, then explain its complexity.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--new-tokens", type=int, default=48)
    ap.add_argument("--draft-len", type=int, default=3)
    args = ap.parse_args()
    cfg = config_from_args(args)
    rep: dict = {"checks": {}}

    check_bf16_runtime("cuda:0"); check_bf16_runtime("cuda:1")
    rep["checks"]["bf16_runtime"] = True
    t0 = time.time()
    target = load_target(cfg)
    asst = load_assistant(cfg, train=False, dtype="bfloat16")
    rep["load_seconds"] = time.time() - t0
    rep["target_type"] = type(target).__name__
    rep["placement"] = placement_report(target)
    rep["gpu_after_load"] = gpu_memory_snapshot()
    tcfg = get_text_config(target)
    rep["kv_producers"] = repr(discover_kv_producers(tcfg))
    tok = load_tokenizer(cfg.paths.target_bf16)
    embed = target.get_input_embeddings()
    dev0 = next(target.parameters()).device

    per_prompt = []
    for prompt in PROMPTS:
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)["input_ids"].to(dev0)
        p = ids.shape[1]
        with torch.no_grad():
            o = target(input_ids=ids, output_hidden_states=True, return_shared_kv_states=True, use_cache=False)
        validate_shared_kv(o.shared_kv_states, tcfg, seq_len=p)
        kv = crop_kv(o.shared_kv_states, p)
        last_h = o.hidden_states[-1][:, -1:]
        x_p = o.logits[:, -1:].argmax(-1)

        cap: dict = {}
        def pre(m, a, kw): cap.setdefault("kw", kw)
        def post(m, a, kw, out): cap.setdefault("out", out)
        h1 = asst.register_forward_pre_hook(pre, with_kwargs=True); h2 = asst.register_forward_hook(post, with_kwargs=True)
        stats = SpecStats()
        with count_acceptance(stats):
            spec = generate_greedy(target, ids, args.new_tokens, assistant=asst, num_assistant_tokens=args.draft_len)
        h1.remove(); h2.remove()
        base = generate_greedy(target, ids, args.new_tokens)
        n = min(spec.shape[1], base.shape[1])
        equal = bool(torch.equal(spec[:, :n], base[:, :n]))

        ref_in = torch.cat([embed(x_p), last_h], dim=-1)
        in_err = (cap["kw"]["inputs_embeds"].to(ref_in.device).float() - ref_in.float()).abs().max().item()
        pos_ok = bool(torch.equal(cap["kw"]["position_ids"].cpu(), prefix_position_ids(1, p, "cpu")))
        mine = draft_one_step(asst, embed, x_p.to(asst.device), last_h.to(asst.device), 
                              {k: (a.to(asst.device), b.to(asst.device)) for k, (a, b) in kv.items()},
                              cap["kw"].get("attention_mask"), prefix_position_ids(1, p, asst.device))
        lg_err = (mine.logits.float().cpu() - cap["out"].logits.float().cpu()).abs().max().item()
        per_prompt.append({
            "prompt_len": p, "kv": kv_signature(o.shared_kv_states), "inputs_embeds_max_abs_err": in_err,
            "position_ids_match": pos_ok, "logits_max_abs_err_vs_official": lg_err,
            "argmax_match": bool(torch.equal(mine.logits.argmax(-1).cpu(), cap["out"].logits.argmax(-1).cpu())),
            "greedy_identical_with_and_without_assistant": equal, "spec_stats": stats.as_dict(),
            "generated_len": [int(spec.shape[1]), int(base.shape[1])],
        })
    rep["prompts"] = per_prompt
    rep["gpu_peak"] = gpu_memory_snapshot()
    rep["ok"] = all(x["position_ids_match"] and x["argmax_match"] and x["greedy_identical_with_and_without_assistant"]
                    for x in per_prompt)
    out = cfg.paths.reports / "phase_b_real.json"
    write_json_atomic(out, rep)
    print(f"wrote {out}; ok={rep['ok']}")
    for x in per_prompt:
        print({k: v for k, v in x.items() if k != "kv"})
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
