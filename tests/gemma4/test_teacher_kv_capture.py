import torch

from gemma4_mtp.kv_capture import ATTENTION_TYPES, crop_kv, validate_shared_kv
from gemma4_mtp.teacher_forward import teacher_forward


def _ids(n, b=1, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, 120, (b, n), generator=g)


def test_keys_and_shapes(tiny_models):
    target, _ = tiny_models
    ids = _ids(20)
    out = target(input_ids=ids, output_hidden_states=True, return_shared_kv_states=True, use_cache=False)
    assert set(ATTENTION_TYPES) <= set(out.shared_kv_states.keys())
    validate_shared_kv(out.shared_kv_states, target.config.get_text_config(), seq_len=20)


def test_prefix_kv_equals_separate_prefix_forward(tiny_models):
    """KV of the prefix computed inside prefix+continuation == KV from a prefix-only forward (causality)."""
    target, _ = tiny_models
    full, p = _ids(24), 16
    with torch.no_grad():
        a = target(input_ids=full, return_shared_kv_states=True, use_cache=False).shared_kv_states
        b = target(input_ids=full[:, :p], return_shared_kv_states=True, use_cache=False).shared_kv_states
    a = crop_kv(a, p)
    for t in ATTENTION_TYPES:
        assert a[t][0].shape == b[t][0].shape
        torch.testing.assert_close(a[t][0], b[t][0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(a[t][1], b[t][1], rtol=1e-4, atol=1e-4)


def test_future_tokens_do_not_change_prefix_features(tiny_models):
    target, _ = tiny_models
    p, h = 12, 4
    base = _ids(p + 1 + h)
    alt = base.clone()
    alt[:, p + 1 :] = (alt[:, p + 1 :] + 7) % 120 + 3  # different continuation after x_t
    a = teacher_forward(target, base, p, h)
    b = teacher_forward(target, alt, p, h)
    torch.testing.assert_close(a.last_hidden, b.last_hidden, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(a.teacher_logits[:, 0], b.teacher_logits[:, 0], rtol=1e-5, atol=1e-5)
    for t in ATTENTION_TYPES:
        torch.testing.assert_close(a.prefix_kv[t][0], b.prefix_kv[t][0], rtol=1e-5, atol=1e-5)


def test_logit_alignment_matches_full_logits(tiny_models):
    """logits[j] must be the full-sequence logits at position t+j (predicts x_{t+j+1})."""
    target, _ = tiny_models
    p, h = 10, 4
    ids = _ids(p + 1 + h)
    with torch.no_grad():
        full = target(input_ids=ids, use_cache=False).logits
    tb = teacher_forward(target, ids, p, h)
    torch.testing.assert_close(tb.teacher_logits, full[:, p : p + h], rtol=1e-4, atol=1e-4)
    assert torch.equal(tb.draft_inputs[:, 0], ids[:, p])
    assert torch.equal(tb.targets, ids[:, p + 1 :])
    assert torch.equal(tb.draft_inputs[:, 1:], tb.targets[:, :-1])


def test_target_gets_no_grad(tiny_models):
    target, _ = tiny_models
    assert not any(p.requires_grad for p in target.parameters())
    tb = teacher_forward(target, _ids(15), 10, 4)
    assert not tb.last_hidden.requires_grad and not tb.teacher_logits.requires_grad
