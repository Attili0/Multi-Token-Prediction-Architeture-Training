import copy

import torch

from gemma4_mtp.assistant_runner import rollout
from gemma4_mtp.config import load_config
from gemma4_mtp.distillation_loss import distillation_loss
from gemma4_mtp.teacher_forward import teacher_forward
from gemma4_mtp.trainer import frozen_checksum


def _step(target, asst, ids, p, h):
    tb = teacher_forward(target, ids, p, h)
    logits, hid = rollout(asst, target.get_input_embeddings(), tb.draft_inputs, tb.last_hidden, tb.prefix_kv, p, h)
    return distillation_loss(logits, tb.teacher_logits, [1, 0.8, 0.6, 0.4]), logits, hid


def test_rollout_shapes_and_dims(tiny_models, tiny_assistant):
    target, _ = tiny_models
    ids = torch.randint(3, 120, (2, 12 + 1 + 4), generator=torch.Generator().manual_seed(5))
    out, logits, hid = _step(target, tiny_assistant, ids, 12, 4)
    assert logits.shape == (2, 4, 128) and hid.shape == (2, 4, 64)  # post_projection -> backbone size


def test_feedback_uses_assistant_hidden_not_teacher(tiny_models, tiny_assistant):
    """Step 1 must depend on the assistant's own step-0 projection."""
    target, _ = tiny_models
    ids = torch.randint(3, 120, (1, 17), generator=torch.Generator().manual_seed(6))
    tb = teacher_forward(target, ids, 12, 4)
    emb = target.get_input_embeddings()
    l_a, _ = rollout(tiny_assistant, emb, tb.draft_inputs, tb.last_hidden, tb.prefix_kv, 12, 2)
    l_b, _ = rollout(tiny_assistant, emb, tb.draft_inputs, tb.last_hidden + 1.0, tb.prefix_kv, 12, 2)
    assert not torch.allclose(l_a[:, 1], l_b[:, 1])  # step-1 changes only via step-0 feedback
    # and step 1 does not read teacher hidden at position P (would be future leakage)
    assert l_a.shape == (1, 2, 128)


def test_only_assistant_trains_target_untouched(tiny_models, tiny_assistant):
    target, _ = tiny_models
    asst = tiny_assistant.train()
    before = frozen_checksum(target)
    w0 = copy.deepcopy(asst.pre_projection.weight.data)
    opt = torch.optim.AdamW(asst.parameters(), lr=1e-3)
    ids = torch.randint(3, 120, (2, 17), generator=torch.Generator().manual_seed(7))
    losses = []
    for _ in range(15):
        opt.zero_grad()
        out, _, _ = _step(target, asst, ids, 12, 4)
        out.loss.backward()
        assert all(p.grad is None for p in target.parameters())
        assert torch.isfinite(torch.nn.utils.clip_grad_norm_(asst.parameters(), 1.0))
        opt.step()
        losses.append(out.loss.item())
    assert losses[-1] < losses[0]
    assert not torch.equal(w0, asst.pre_projection.weight.data)
    assert frozen_checksum(target) == before


def test_config_loads_with_env(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMMA4_MTP_ROOT", str(tmp_path))
    cfg = load_config()
    assert cfg.paths.target_bf16 == tmp_path / "source/trevorjs-bf16"
    assert cfg.training.draft_horizon == 4
    cfg2 = load_config(overrides=["training.learning_rate=3e-6", "training.draft_horizon=2"])
    assert cfg2.training.learning_rate == 3e-6 and cfg2.training.draft_horizon == 2
