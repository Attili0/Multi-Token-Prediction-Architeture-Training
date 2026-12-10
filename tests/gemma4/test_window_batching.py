"""Running the K drafting windows of one sequence as ONE assistant batch must equal K independent windows.

Windows have different prefix lengths; ``stack_windows`` left-pads the shared KV and masks the padding. The tiny
sliding window (8) is shorter than most prefixes, so the sliding-window mask semantics are exercised as well.
"""

import torch

from gemma4_mtp.assistant_runner import rollout
from gemma4_mtp.config import load_config
from gemma4_mtp.teacher_forward import stack_windows, teacher_forward_multi
from gemma4_mtp.trainer import train_step_group, train_step_multi

H = 4
TS = [5, 12, 20, 33, 50]


def _tbs(target):
    ids = torch.randint(3, 120, (1, 60), generator=torch.Generator().manual_seed(21))
    return ids, teacher_forward_multi(target, ids, TS, H)


def test_stacked_logits_equal_per_window(tiny_models, tiny_assistant):
    target, _ = tiny_models
    emb = target.get_input_embeddings()
    _, tbs = _tbs(target)
    sw = stack_windows(tbs, "cpu")
    with torch.no_grad():
        lb, _ = rollout(tiny_assistant, emb, sw.draft_inputs, sw.last_hidden, sw.prefix_kv, sw.prefix_len, H,
                        attention_mask=sw.attention_mask, position_ids=sw.position_ids)
        for i, tb in enumerate(tbs):
            ls, _ = rollout(tiny_assistant, emb, tb.draft_inputs, tb.last_hidden, tb.prefix_kv, tb.prefix_len, H)
            torch.testing.assert_close(lb[i : i + 1], ls, rtol=1e-4, atol=1e-4)


def test_window_batch_gradients_match(tiny_models, tiny_assistant, tmp_path, monkeypatch):
    target, _ = tiny_models
    monkeypatch.setenv("GEMMA4_MTP_ROOT", str(tmp_path))
    ids, _ = _tbs(target)
    emb = target.get_input_embeddings()
    grads, metrics = [], []
    for wb in (1, 3, 8):
        cfg = load_config(overrides=[f"training.window_batch={wb}", "training.draft_horizon=4"])
        tiny_assistant.zero_grad(set_to_none=True)
        m = train_step_multi(cfg, target, tiny_assistant, ids, TS, emb, torch.float32, True, 1.0)
        grads.append({n: p.grad.clone() for n, p in tiny_assistant.named_parameters() if p.grad is not None})
        metrics.append(m)
    for g, m in zip(grads[1:], metrics[1:], strict=True):
        assert g.keys() == grads[0].keys()
        for n in g:
            torch.testing.assert_close(g[n], grads[0][n], rtol=1e-3, atol=1e-5, msg=lambda s, n=n: f"{n}: {s}")
        assert abs(m["loss"] - metrics[0]["loss"]) < 1e-5
        torch.testing.assert_close(m["kl"], metrics[0]["kl"], rtol=1e-4, atol=1e-5)


def test_group_of_sequences_equals_accumulation(tiny_models, tiny_assistant, tmp_path, monkeypatch):
    """One batch holding the windows of several sequences = accumulating them one by one, window by window.

    The sequences have different lengths and window counts, so the per-sequence weighting is exercised.
    """
    target, _ = tiny_models
    monkeypatch.setenv("GEMMA4_MTP_ROOT", str(tmp_path))
    emb = target.get_input_embeddings()
    gen = torch.Generator().manual_seed(31)
    seqs = [(torch.randint(3, 120, (1, 60), generator=gen), [5, 12, 20, 33, 50]),
            (torch.randint(3, 120, (1, 30), generator=gen), [3, 9, 22])]

    def grads_of(fn):
        tiny_assistant.zero_grad(set_to_none=True)
        m = fn()
        return {n: p.grad.clone() for n, p in tiny_assistant.named_parameters() if p.grad is not None}, m

    legacy = load_config(overrides=["training.window_batch=1"])
    g_ref, m_ref = grads_of(lambda: [train_step_multi(legacy, target, tiny_assistant, i, t, emb, torch.float32, True, 0.5)
                                     for i, t in seqs])
    batched = load_config(overrides=["training.window_batch=32"])
    g, m = grads_of(lambda: train_step_group(batched, target, tiny_assistant, seqs, emb, torch.float32, True, 1.0))
    assert g.keys() == g_ref.keys()
    for n in g:
        torch.testing.assert_close(g[n], g_ref[n], rtol=1e-3, atol=1e-5)
    assert abs(m["loss"] - 0.5 * (m_ref[0]["loss"] + m_ref[1]["loss"])) < 1e-5
