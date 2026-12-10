"""Explicit PyTorch training loop for the MTP assistant (target frozen, features on the fly)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

from .assistant_runner import rollout
from .checkpointing import latest_checkpoint, load_trainer_state, save_checkpoint
from .config import Config
from .data import BatchSampler, SequenceSampler, TokenStore
from .distillation_loss import distillation_loss
from .io_utils import write_json_atomic
from .load_monitor import LoadMonitor
from .metrics import MeanTracker
from .model_loader import gpu_memory_snapshot, to_dtype
from .teacher_forward import stack_windows, teacher_forward, teacher_forward_multi
from .thermal import wait_if_hot

log = logging.getLogger(__name__)


def frozen_checksum(model: torch.nn.Module, max_tensors: int = 12) -> str:
    """Cheap fingerprint of the frozen target: hashes bytes of evenly spaced parameters."""
    params = [(n, p) for n, p in model.named_parameters()]
    step = max(len(params) // max_tensors, 1)
    h = hashlib.sha256()
    for n, p in params[::step][:max_tensors]:
        h.update(n.encode())
        h.update(p.detach().flatten()[:4096].float().cpu().numpy().tobytes())
    return h.hexdigest()


def assert_target_frozen(target: torch.nn.Module) -> None:
    bad = [n for n, p in target.named_parameters() if p.requires_grad]
    if bad:
        raise AssertionError(f"target has trainable parameters: {bad[:5]}")


def make_optimizer(assistant: torch.nn.Module, cfg: Config):
    t = cfg.training
    params = [p for p in assistant.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": t.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if t.optimizer == "adamw_8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(groups, lr=t.learning_rate, betas=(0.9, 0.95))
    return torch.optim.AdamW(groups, lr=t.learning_rate, betas=(0.9, 0.95), fused=True)


def make_scheduler(optimizer, cfg: Config):
    t = cfg.training
    warm = max(int(t.warmup_ratio * t.max_steps), 1)

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(t.max_steps - warm, 1)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def train_step_batch(
    cfg: Config, target, assistant, batch_ids: torch.Tensor, prefix_len: int, embed_fn, autocast_dtype
):
    """One micro-batch: frozen teacher forward, assistant rollout, distillation loss."""
    h = cfg.training.draft_horizon
    tb = teacher_forward(target, batch_ids, prefix_len, h)
    dev = next(assistant.parameters()).device
    kv = {k: (v[0].to(dev), v[1].to(dev)) for k, v in tb.prefix_kv.items()}
    with torch.autocast(device_type=dev.type, dtype=autocast_dtype):
        logits, _ = rollout(
            assistant, embed_fn, tb.draft_inputs.to(embed_fn.weight.device), tb.last_hidden.to(dev), kv, prefix_len, h
        )
    out = distillation_loss(
        logits,
        tb.teacher_logits,
        cfg.loss.horizon_weights,
        cfg.loss.temperature,
        cfg.loss.kl_weight if cfg.loss.type != "ce" else 0.0,
        cfg.loss.ce_weight if cfg.loss.type == "kl_plus_ce" else 0.0,
    )
    return out


@torch.no_grad()
def evaluate(cfg: Config, target, assistant, store: TokenStore, embed_fn, autocast_dtype, n_batches: int) -> dict:
    """Deterministic validation: KL/CE/top-1/accepted-length overall and per domain."""
    was_training = assistant.training
    assistant.eval()
    sampler = BatchSampler(
        store, cfg.training.draft_horizon, cfg.training.context_lengths, cfg.training.max_sequence_length,
        1, seed=1234,
    )
    overall, per_domain = MeanTracker(), {}
    for _ in range(n_batches):
        ids, p, doms = sampler.next()
        out = train_step_batch(cfg, target, assistant, ids, p, embed_fn, autocast_dtype)
        dom = doms[0]
        tr = per_domain.setdefault(dom, MeanTracker())
        for t in (overall, tr):
            t.update("loss", out.loss.item())
            t.update("kl", out.kl)
            t.update("top1", out.top1_match)
            t.update("accepted_len", out.accepted_len)
    assistant.train(was_training)
    return {"overall": overall.as_dict(), "per_domain": {d: t.as_dict() for d, t in per_domain.items()}}


def train_step_group(cfg: Config, target, assistant, seqs: list[tuple[torch.Tensor, list[int]]], embed_fn,
                     autocast_dtype, train: bool = True, scale: float = 1.0, before_forward=None) -> dict:
    """Several sequences = one assistant batch.

    First one frozen-target forward per sequence (collecting all drafting windows), then the assistant runs the windows
    in chunks of ``training.window_batch`` (+ backward if ``train``). Every sequence weighs the same regardless of its
    number of windows, so the gradient equals accumulating ``train_step_multi`` over the sequences with scale 1/n —
    but the assistant's weights are read and its gradients written once per chunk instead of once per window.

    Returns the weighted means of: loss, kl[H], top1[H] (vs teacher argmax), accepted_len (vs teacher argmax),
    accepted_len_data (assistant argmax chain vs the actual next tokens of the sequence).
    """
    h = cfg.training.draft_horizon
    dev = next(assistant.parameters()).device
    windows, weights = [], []
    for ids, ts in seqs:
        if before_forward is not None:
            before_forward()
        batch = teacher_forward_multi(target, ids, ts, h, out_device=dev)
        windows += batch
        weights += [1.0 / (len(batch) * len(seqs))] * len(batch)
    acc = {"loss": 0.0, "kl": 0.0, "top1": 0.0, "accepted_len": 0.0, "accepted_len_data": 0.0, "ce": 0.0}
    wb = max(1, cfg.training.window_batch)
    for i in range(0, len(windows), wb):
        sw = stack_windows(windows[i : i + wb], dev)
        w = torch.tensor(weights[i : i + wb], dtype=torch.float32, device=dev)
        frac = float(w.sum())
        with torch.set_grad_enabled(train), torch.autocast(device_type=dev.type, dtype=autocast_dtype):
            logits, _ = rollout(assistant, embed_fn, sw.draft_inputs.to(embed_fn.weight.device), sw.last_hidden,
                                sw.prefix_kv, sw.prefix_len, h, attention_mask=sw.attention_mask,
                                position_ids=sw.position_ids)
        out = distillation_loss(
            logits, sw.teacher_logits, cfg.loss.horizon_weights, cfg.loss.temperature,
            cfg.loss.kl_weight if cfg.loss.type != "ce" else 0.0,
            cfg.loss.ce_weight if cfg.loss.type == "kl_plus_ce" else 0.0,
            sample_weights=w,
            student_softcap=cfg.loss.student_softcap,
        )
        if train:
            (out.loss * scale * frac).backward()
        with torch.no_grad():
            dmatch = (logits.argmax(-1) == sw.targets.to(logits.device)).float()
        acc["loss"] += out.loss.item() * frac
        acc["kl"] = acc["kl"] + out.kl.cpu() * frac
        acc["ce"] = acc["ce"] + out.ce.cpu() * frac
        acc["top1"] = acc["top1"] + out.top1_match.cpu() * frac
        acc["accepted_len"] += out.accepted_len.item() * frac
        acc["accepted_len_data"] += float((dmatch.cumprod(dim=1).sum(dim=1) * w.to(dmatch.device)).sum())
    return acc


def train_step_multi(cfg: Config, target, assistant, ids: torch.Tensor, ts: list[int], embed_fn, autocast_dtype,
                     train: bool = True, scale: float = 1.0) -> dict:
    """One sequence: one frozen-target forward + len(ts) drafting windows (see ``train_step_group``)."""
    return train_step_group(cfg, target, assistant, [(ids, ts)], embed_fn, autocast_dtype, train, scale)


@torch.no_grad()
def evaluate_seq(cfg: Config, target, assistant, store: TokenStore, embed_fn, autocast_dtype,
                 n_seqs: int | None = None, k: int | None = None) -> dict:
    """Deterministic evaluation on whole sequences (K windows each); overall and per domain."""
    t = cfg.training
    n_seqs = n_seqs or t.eval_sequences
    k = k or t.eval_positions_per_seq
    was_training = assistant.training
    assistant.eval()
    sampler = SequenceSampler(store, t.draft_horizon, t.max_sequence_length, k, seed=1234)
    order = np.random.default_rng(99).permutation(sampler.valid)[:n_seqs]
    overall, per_domain = MeanTracker(), {}
    for i in order:
        ids, lo = sampler.window(int(i))
        ts = sampler.choose_ts(len(ids), lo, k)
        dom = store.domains[int(store.domain_idx[int(i)])]
        r = train_step_multi(cfg, target, assistant, torch.from_numpy(ids.astype("int64"))[None], ts, embed_fn,
                             autocast_dtype, train=False)
        tr = per_domain.setdefault(dom, MeanTracker())
        for tracker in (overall, tr):
            for key, val in r.items():
                tracker.update(key, val)
    assistant.train(was_training)
    return {"overall": overall.as_dict(), "per_domain": {d: tr.as_dict() for d, tr in per_domain.items()},
            "n_sequences": len(order), "positions_per_seq": k}


def run_training(cfg: Config, target, assistant, train_store: TokenStore, val_store: TokenStore, run_dir: Path,
                 resume: bool = True) -> dict:
    t = cfg.training
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = cfg.paths.checkpoints / run_dir.name  # per-run: runs never resume from each other
    write_json_atomic(run_dir / "config_resolved.json", json.loads(cfg.model_dump_json()))
    assert_target_frozen(target)
    target_sum = frozen_checksum(target)
    autocast_dtype = to_dtype(t.dtype)
    embed_fn = target.get_input_embeddings()
    assistant.train()
    if t.gradient_checkpointing:
        assistant.gradient_checkpointing_enable()
    if t.freeze_output_embedding:
        head = assistant.get_output_embeddings().weight
        head.requires_grad_(False)
        log.info("output embedding frozen (%.1f M parameters not trained)", head.numel() / 1e6)
    optimizer = make_optimizer(assistant, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    bos = getattr(target.config.get_text_config(), "bos_token_id", None)
    sampler = SequenceSampler(train_store, t.draft_horizon, t.max_sequence_length, t.positions_per_seq, t.seed,
                              t.domain_weights or None, bos if bos is not None else 2)

    step, tokens_seen, best, bad_evals = 0, 0, -1.0, 0
    ck = latest_checkpoint(ckpt_dir) if resume else None
    if ck is not None:
        from safetensors.torch import load_file

        sd = load_file(str(ck / "assistant" / "model.safetensors"))
        missing, unexpected = assistant.load_state_dict(sd, strict=False)
        tied_ok = set(missing) <= {"lm_head.weight"}
        if unexpected or not tied_ok:
            raise RuntimeError(f"checkpoint mismatch missing={missing} unexpected={unexpected}")
        st = load_trainer_state(ck, optimizer, scheduler)
        step, tokens_seen = st["step"], st["meta"].get("tokens_seen", 0)
        best, bad_evals = st["meta"].get("best", -1.0), st["meta"].get("bad_evals", 0)
        sampler.load_state(st["meta"]["sampler"])
        log.info("resumed from %s at step %d", ck, step)
    else:
        base = evaluate_seq(cfg, target, assistant, val_store, embed_fn, autocast_dtype)
        write_json_atomic(run_dir / "eval_step0_baseline.json", base)
        log.info("baseline (original assistant) val: %s", base["overall"])
        best = base["overall"]["accepted_len"]

    log_path = run_dir / "train_log.jsonl"
    track = MeanTracker()
    t0 = time.time()
    last_log = t0
    reserved0 = None
    monitor = LoadMonitor() if torch.cuda.is_available() else None
    if monitor:
        monitor.start()
    while step < t.max_steps:
        optimizer.zero_grad(set_to_none=True)
        seqs = []
        for _ in range(t.gradient_accumulation_steps):
            ids, ts, _ = sampler.next()
            seqs.append((ids, ts))
            tokens_seen += ids.numel()
        r = train_step_group(cfg, target, assistant, seqs, embed_fn, autocast_dtype, True, 1.0,
                             before_forward=lambda: wait_if_hot(f"train step {step}"))
        for key, val in r.items():
            track.update(key, val)
        gnorm = torch.nn.utils.clip_grad_norm_(assistant.parameters(), t.max_grad_norm)
        if not torch.isfinite(gnorm):
            raise FloatingPointError(f"non-finite grad norm at step {step}: {gnorm}")
        optimizer.step()
        scheduler.step()
        step += 1

        if step % t.log_steps == 0:
            mem = gpu_memory_snapshot()
            now = time.time()
            sec_per_step, last_log = (now - last_log) / t.log_steps, now  # includes eval/checkpoint/pauses in between
            load = monitor.pop_summary() if monitor else {}
            rec = {"step": step, "tokens": tokens_seen, "lr": scheduler.get_last_lr()[0], "grad_norm": float(gnorm),
                   "elapsed_s": now - t0, "sec_per_step": sec_per_step, "load": load, "gpu": mem, **track.as_dict()}
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            log.info("step %d loss %.4f acc_len %.3f gnorm %.3f | %.2f s/step | %s", step, rec["loss"], rec["accepted_len"],
                     rec["grad_norm"], sec_per_step, " | ".join(
                         f"gpu{g} sm {v['util_sm']}% memctl {v['util_mem']}% {v['power_w']}W mem {v['mem_c']}/{v['mem_c_max']}C "
                         f"core {v['core_c']}C vram {v['vram_gib_max']}GiB" for g, v in load.items()))
            track.reset()
            res = sum(m["reserved_gib"] for m in mem)
            reserved0 = reserved0 or res
            if step > 50 and res > 1.3 * reserved0:
                log.warning("GPU reserved memory grew %.1f -> %.1f GiB", reserved0, res)

        if step % t.eval_steps == 0 or step == t.max_steps:
            ev = evaluate_seq(cfg, target, assistant, val_store, embed_fn, autocast_dtype)
            write_json_atomic(run_dir / f"eval_step{step:07d}.json", ev)
            score = ev["overall"]["accepted_len"]
            log.info("eval step %d: %s", step, ev["overall"])
            if score > best:
                best, bad_evals = score, 0
                assistant.save_pretrained(run_dir / "best.tmp", safe_serialization=True)
                _swap(run_dir / "best.tmp", run_dir / "best")
            else:
                bad_evals += 1
            if bad_evals >= t.early_stopping_patience:
                log.info("early stopping at step %d", step)
                break

        if step % t.save_steps == 0 or step == t.max_steps:
            if frozen_checksum(target) != target_sum:
                raise RuntimeError("TARGET WEIGHTS CHANGED during training")
            meta = {"tokens_seen": tokens_seen, "best": best, "bad_evals": bad_evals, "sampler": sampler.state()}
            save_checkpoint(ckpt_dir, step, assistant, optimizer, scheduler, meta, json.loads(cfg.model_dump_json()))
        if tokens_seen >= t.max_train_tokens:
            break

    if frozen_checksum(target) != target_sum:
        raise RuntimeError("TARGET WEIGHTS CHANGED during training")
    assistant.save_pretrained(run_dir / "last.tmp", safe_serialization=True)  # final weights, independent of "best"
    _swap(run_dir / "last.tmp", run_dir / "last")
    summary = {"steps": step, "tokens_seen": tokens_seen, "best_val_accepted_len": best, "target_checksum": target_sum}
    write_json_atomic(run_dir / "summary.json", summary)
    return summary


def _swap(tmp: Path, final: Path) -> None:
    import os
    import shutil

    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
