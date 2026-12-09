"""One target forward shared by K drafting windows must equal K independent single-window forwards."""

import numpy as np
import torch

from gemma4_mtp.assistant_runner import rollout
from gemma4_mtp.data import Example, SequenceSampler, TokenStore
from gemma4_mtp.teacher_forward import teacher_forward, teacher_forward_multi


def test_multi_equals_single(tiny_models, tiny_assistant):
    target, _ = tiny_models
    h = 4
    ids = torch.randint(3, 120, (1, 40), generator=torch.Generator().manual_seed(11))
    ts = [5, 12, 20, 35]
    multi = teacher_forward_multi(target, ids, ts, h)
    emb = target.get_input_embeddings()
    for t, mb in zip(ts, multi, strict=True):
        sb = teacher_forward(target, ids[:, : t + 1 + h], t, h)
        torch.testing.assert_close(mb.teacher_logits, sb.teacher_logits, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(mb.last_hidden, sb.last_hidden, rtol=1e-4, atol=1e-4)
        for k in sb.prefix_kv:
            torch.testing.assert_close(mb.prefix_kv[k][0], sb.prefix_kv[k][0], rtol=1e-4, atol=1e-4)
        assert torch.equal(mb.draft_inputs, sb.draft_inputs) and torch.equal(mb.targets, sb.targets)
        lm, _ = rollout(tiny_assistant, emb, mb.draft_inputs, mb.last_hidden, mb.prefix_kv, t, h)
        ls, _ = rollout(tiny_assistant, emb, sb.draft_inputs, sb.last_hidden, sb.prefix_kv, t, h)
        torch.testing.assert_close(lm, ls, rtol=1e-4, atol=1e-4)


def test_future_token_independence(tiny_models):
    """Changing tokens after t+H must not change window t (causality / no leakage through the shared forward)."""
    target, _ = tiny_models
    h, t = 3, 10
    a = torch.randint(3, 120, (1, 30), generator=torch.Generator().manual_seed(12))
    b = a.clone(); b[:, t + h + 1 :] = torch.randint(3, 120, (1, 30 - t - h - 1))
    wa = teacher_forward_multi(target, a, [t, 25], h)[0]
    wb = teacher_forward_multi(target, b, [t, 25], h)[0]
    torch.testing.assert_close(wa.teacher_logits, wb.teacher_logits, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(wa.last_hidden, wb.last_hidden, rtol=1e-4, atol=1e-4)


def test_sequence_sampler_bounds():
    rng = np.random.default_rng(0)
    exs = [Example(rng.integers(3, 100, n).astype(np.int32), mp, "d", kind, f"x{i}")
           for i, (n, mp, kind) in enumerate([(30, 1, "text"), (200, 20, "chat"), (500, 1, "text")])]
    st = TokenStore.build(exs)
    s = SequenceSampler(st, 4, 64, 6, seed=3)
    for _ in range(50):
        ids, ts, _ = s.next()
        assert ids.shape[1] <= 64 and all(1 <= t and t + 5 <= ids.shape[1] for t in ts) and ts == sorted(set(ts))
