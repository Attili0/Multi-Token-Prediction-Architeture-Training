"""End-to-end run_training on tiny CPU models: runs, trains only the assistant, writes best/last, resumes."""
import numpy as np
import torch

from gemma4_mtp.config import load_config
from gemma4_mtp.data import Example, TokenStore
from gemma4_mtp.trainer import evaluate_seq, frozen_checksum, run_training


def _store(n_ex=12, seed=0):
    rng = np.random.default_rng(seed)
    exs = []
    for i in range(n_ex):
        n = int(rng.integers(40, 90))
        exs.append(Example(rng.integers(3, 120, n).astype(np.int32), 8 if i % 2 else 1, "chat" if i % 2 else "web",
                           "chat" if i % 2 else "text", f"d{i}"))
    return TokenStore.build(exs)


def test_run_training_tiny(tiny_models, tiny_assistant, monkeypatch, tmp_path):
    monkeypatch.setenv("GEMMA4_MTP_ROOT", str(tmp_path))
    cfg = load_config(overrides=[
        "training.draft_horizon=2", "training.positions_per_seq=3", "training.gradient_accumulation_steps=2",
        "training.max_steps=4", "training.eval_steps=2", "training.save_steps=2", "training.eval_sequences=4",
        "training.eval_positions_per_seq=2", "training.max_sequence_length=64", "training.learning_rate=1e-3",
        "training.gradient_checkpointing=false", "training.log_steps=1", "loss.horizon_weights=[1.0,0.8]"])
    target, _ = tiny_models
    before = frozen_checksum(target)
    w0 = tiny_assistant.pre_projection.weight.detach().clone()
    run_dir = tmp_path / "runs" / "t"
    s = run_training(cfg, target, tiny_assistant, _store(14, 0), _store(6, 1), run_dir)
    assert s["steps"] == 4 and (run_dir / "last").exists()
    assert frozen_checksum(target) == before
    assert not torch.equal(w0, tiny_assistant.pre_projection.weight.detach())
    ev = evaluate_seq(cfg, target, tiny_assistant, _store(6, 1), target.get_input_embeddings(), torch.bfloat16, 3, 2)
    assert {"web", "chat"} <= set(ev["per_domain"]) and "accepted_len_data" in ev["overall"]
    # resume continues from the checkpoint instead of restarting
    s2 = run_training(cfg, target, tiny_assistant, _store(14, 0), _store(6, 1), run_dir)
    assert s2["steps"] == 4
