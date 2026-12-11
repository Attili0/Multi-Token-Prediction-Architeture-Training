"""Acceptance in the HF path on exactly the prompts used by run_baseline.py (same token windows), per prompt,
for several assistants. Used to tell sampling noise from a HF-vs-llama.cpp contract difference."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import torch  # noqa: E402
from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import TokenStore  # noqa: E402
from gemma4_mtp.hf_generation_adapter import SpecStats, count_acceptance, generate_greedy  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.model_loader import load_assistant, load_target  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(); add_config_args(ap)
    ap.add_argument("--assistant", action="append", required=True)
    ap.add_argument("--ctx", type=int, default=256); ap.add_argument("--prompts", type=int, default=30)
    ap.add_argument("--new", type=int, default=128); ap.add_argument("--draft", type=int, default=4)
    a = ap.parse_args(); cfg = config_from_args(a)
    store = TokenStore.load(cfg.paths.datasets / "processed" / "pilot" / "test.npz")
    prompts, buf = [], []
    for i in range(len(store)):                       # same windowing as run_baseline.build_prompts
        buf.extend(store[i].ids.tolist())
        if len(buf) >= a.ctx:
            prompts.append(buf[: a.ctx]); buf = []
        if len(prompts) >= a.prompts + 2:
            break
    prompts = prompts[2:]                             # drop the 2 llama warm-up prompts
    target = load_target(cfg); dev = target.get_input_embeddings().weight.device
    out = {}
    for spec in a.assistant:
        name, path = spec.split("=", 1)
        asst = load_assistant(cfg, path=path, train=False, dtype="bfloat16")
        per = []
        for p in prompts:
            ids = torch.tensor([p], device=dev); st = SpecStats()
            with count_acceptance(st):
                generate_greedy(target, ids, a.new, assistant=asst, num_assistant_tokens=a.draft)
            per.append({"proposed": st.proposed, "accepted": st.accepted, "cycles": st.cycles})
        P = sum(x["proposed"] for x in per); A = sum(x["accepted"] for x in per); C = sum(x["cycles"] for x in per)
        out[name] = {"acceptance": A / P, "mean_accepted_per_cycle": A / C, "per_prompt": per}
        print(name, "acceptance", round(A / P, 4), "acc/cycle", round(A / C, 3), flush=True)
        del asst; torch.cuda.empty_cache()
    write_json_atomic(cfg.paths.reports / "hf_same_prompts.json", out)

if __name__ == "__main__":
    main()
