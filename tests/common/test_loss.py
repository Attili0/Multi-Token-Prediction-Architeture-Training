import torch

from gemma4_mtp.distillation_loss import distillation_loss, valid_vocab_mask

W = [1.0, 0.8, 0.6, 0.4]


def test_kl_zero_for_identical():
    t = torch.randn(2, 4, 50)
    out = distillation_loss(t.clone(), t, W, ce_weight=0.0)
    assert out.kl.abs().max() < 1e-5 and out.top1_match.min() == 1 and out.accepted_len == 4


def test_neg_inf_teacher_logits_are_safe():
    t = torch.randn(2, 4, 50)
    t[..., 7] = float("-inf")
    t[..., 30:33] = float("-inf")
    a = torch.randn(2, 4, 50, requires_grad=True)
    out = distillation_loss(a, t, W)
    assert torch.isfinite(out.loss) and out.num_valid_vocab == 46
    out.loss.backward()
    assert torch.isfinite(a.grad).all() and a.grad[..., 7].abs().sum() == 0  # masked entries get no gradient


def test_mask_derived_from_logits_not_ids():
    t = torch.randn(1, 2, 10)
    t[..., 3] = float("-inf")
    assert valid_vocab_mask(t).tolist() == [i != 3 for i in range(10)]


def test_loss_decreases_toward_teacher():
    t = torch.randn(1, 4, 40)
    a = torch.zeros(1, 4, 40, requires_grad=True)
    opt = torch.optim.Adam([a], lr=0.1)
    first = None
    for _ in range(200):
        opt.zero_grad()
        o = distillation_loss(a, t, W, ce_weight=0.0)
        first = first if first is not None else o.kl.mean().item()
        o.loss.backward()
        opt.step()
    # KL must shrink toward the teacher (CE-to-argmax of a soft teacher cannot reach 0, so check KL).
    assert o.kl.mean().item() < first * 0.2
