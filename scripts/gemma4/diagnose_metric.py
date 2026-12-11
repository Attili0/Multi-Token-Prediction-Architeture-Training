"""Metric diagnosis: why can KL fall a lot while top-1 agreement with the target barely moves?

For every (window, draft step) position it records the teacher's confidence (max prob, margin to the runner-up,
entropy), the assistant's KL to the teacher, whether the assistant's argmax equals the teacher's argmax, and the
rank the assistant gives to the teacher's argmax. Aggregates:
  * agreement and KL by teacher-confidence bin (where do the mismatches live? how much KL do they carry?);
  * rank histogram of the teacher's argmax under the assistant (near-tie mismatches vs. real misses);
  * share of the total KL carried by agreeing positions (KL can fall there without changing any argmax).
Several assistants can be compared on identical positions (target loaded once).

  diagnose_metric.py --store p2/onpolicy_greedy_val.npz --assistant original=<path> --assistant h1=<path> --out reports/x.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from gemma4_mtp.assistant_runner import rollout  # noqa: E402
from gemma4_mtp.config import add_config_args, config_from_args  # noqa: E402
from gemma4_mtp.data import SequenceSampler, TokenStore  # noqa: E402
from gemma4_mtp.distillation_loss import valid_vocab_mask  # noqa: E402
from gemma4_mtp.io_utils import write_json_atomic  # noqa: E402
from gemma4_mtp.model_loader import load_assistant, load_target, to_dtype  # noqa: E402
from gemma4_mtp.teacher_forward import teacher_forward_multi  # noqa: E402

BINS = [0.0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0001]


@torch.no_grad()
def collect(cfg, target, assistants: dict, store: TokenStore, n_seqs: int, k: int, domain: str | None,
            softcaps: dict | None = None) -> dict:
    h = cfg.training.draft_horizon
    embed_fn = target.get_input_embeddings()
    sampler = SequenceSampler(store, h, cfg.training.max_sequence_length, k, seed=1234)
    valid = sampler.valid
    if domain:
        valid = [i for i in valid if store.domains[int(store.domain_idx[int(i)])].startswith(domain)]
    order = np.random.default_rng(99).permutation(valid)[:n_seqs]
    rows = {n: [] for n in assistants}
    teach = []  # per position: step, pmax, margin, entropy
    autocast = to_dtype(cfg.training.dtype)
    for i in order:
        ids, lo = sampler.window(int(i))
        ts = sampler.choose_ts(len(ids), lo, k)
        for tb in teacher_forward_multi(target, torch.from_numpy(ids.astype("int64"))[None], ts, h):
            t_logits = tb.teacher_logits.float()
            mask = valid_vocab_mask(t_logits)
            tl = F.log_softmax(t_logits[..., mask], dim=-1)  # [1,H,V']
            tp = tl.exp()
            top2 = tp.topk(2, dim=-1).values
            ent = -(tp * tl).sum(-1)
            tarr = tp.argmax(-1)
            teach.append(np.stack([np.arange(h), top2[0, :, 0].cpu().numpy(), (top2[0, :, 0] - top2[0, :, 1]).cpu().numpy(),
                                   ent[0].cpu().numpy()], 1))
            for name, asst in assistants.items():
                dev = next(asst.parameters()).device
                kv = {kk: (v[0].to(dev), v[1].to(dev)) for kk, v in tb.prefix_kv.items()}
                with torch.autocast(device_type=dev.type, dtype=autocast):
                    logits, _ = rollout(asst, embed_fn, tb.draft_inputs.to(embed_fn.weight.device), tb.last_hidden.to(dev),
                                        kv, tb.prefix_len, h)
                al_raw = logits.float().to(tl.device)[..., mask]
                cap = (softcaps or {}).get(name)
                if cap:
                    al_raw = cap * torch.tanh(al_raw / cap)
                al = F.log_softmax(al_raw, dim=-1)
                kl = (tp * (tl - al)).sum(-1)[0]
                # rank of the teacher argmax under the assistant (1 = agrees)
                a_at = al.gather(-1, tarr.unsqueeze(-1)).squeeze(-1)
                rank = 1 + (al > a_at.unsqueeze(-1)).sum(-1)[0]
                rows[name].append(np.stack([kl.cpu().numpy(), rank.cpu().numpy(), a_at[0].exp().cpu().numpy()], 1))
    teach = np.concatenate(teach)
    return {"teach": teach, "rows": {n: np.concatenate(v) for n, v in rows.items()}, "n_windows": len(teach) // h}


def summarize(teach: np.ndarray, rows: np.ndarray, h: int) -> dict:
    kl, rank, p_star = rows[:, 0], rows[:, 1], rows[:, 2]
    pmax = teach[:, 1]
    agree = rank == 1
    out = {"positions": int(len(kl)), "mean_kl": float(kl.mean()), "top1_agreement": float(agree.mean()),
           "by_step": {int(j): {"top1": float(agree[teach[:, 0] == j].mean()), "kl": float(kl[teach[:, 0] == j].mean())} for j in range(h)},
           "kl_share_from_agreeing_positions": float(kl[agree].sum() / kl.sum()),
           "mean_kl_agree": float(kl[agree].mean()), "mean_kl_disagree": float(kl[~agree].mean()) if (~agree).any() else None,
           "rank_hist": {"1": float((rank == 1).mean()), "2": float((rank == 2).mean()), "3-5": float(((rank >= 3) & (rank <= 5)).mean()),
                         ">5": float((rank > 5).mean())},
           "mean_student_prob_on_teacher_argmax": float(p_star.mean()), "bins": []}
    for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
        m = (pmax >= lo) & (pmax < hi)
        if m.any():
            out["bins"].append({"teacher_pmax": f"[{lo:.2f},{min(hi, 1):.2f})", "share_positions": float(m.mean()),
                                "top1_agreement": float(agree[m].mean()), "mean_kl": float(kl[m].mean()),
                                "share_of_mismatches": float((~agree & m).sum() / max((~agree).sum(), 1)),
                                "share_of_total_kl": float(kl[m].sum() / kl.sum())})
    # near-tie mismatches: teacher margin (p1-p2) < 0.1
    nt = teach[:, 2] < 0.1
    out["near_tie"] = {"share_positions_margin<0.1": float(nt.mean()), "top1_agreement_in_near_ties": float(agree[nt].mean()) if nt.any() else None,
                       "share_of_mismatches_in_near_ties": float((~agree & nt).sum() / max((~agree).sum(), 1))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); add_config_args(ap)
    ap.add_argument("--store", required=True, help="path under datasets/processed")
    ap.add_argument("--assistant", action="append", required=True, help="name=path")
    ap.add_argument("--n-seqs", type=int, default=150)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--domain", default=None, help="restrict to domains starting with this prefix")
    ap.add_argument("--out", required=True)
    ap.add_argument("--softcap", action="append", default=[], help="name=cap: soft-cap that assistant's logits (name from --assistant)")
    a = ap.parse_args(); cfg = config_from_args(a)
    store = TokenStore.load(cfg.paths.datasets / "processed" / a.store)
    target = load_target(cfg)
    assistants = {}
    for spec in a.assistant:
        name, path = spec.split("=", 1)
        assistants[name] = load_assistant(cfg, path=path, train=False, dtype="bfloat16")
    caps = {n: float(v) for n, v in (x.split("=", 1) for x in a.softcap)}
    d = collect(cfg, target, assistants, store, a.n_seqs, a.k, a.domain, caps)
    h = cfg.training.draft_horizon
    rep = {"store": a.store, "domain": a.domain, "n_windows": d["n_windows"], "horizon": h,
           "teacher": {"mean_pmax": float(d["teach"][:, 1].mean()), "mean_entropy": float(d["teach"][:, 3].mean())},
           "assistants": {n: summarize(d["teach"], r, h) for n, r in d["rows"].items()}}
    write_json_atomic(Path(a.out), rep)
    for n, s in rep["assistants"].items():
        print(n, {k: s[k] for k in ("mean_kl", "top1_agreement", "kl_share_from_agreeing_positions", "rank_hist", "near_tie")})


if __name__ == "__main__":
    main()
