"""Speculative decoding must not change greedy output of the target (even with an untrained drafter)."""

import torch

from gemma4_mtp.hf_generation_adapter import SpecStats, count_acceptance, generate_greedy


def test_greedy_identical_with_random_assistant(tiny_models, tiny_assistant):
    target, _ = tiny_models
    asst = tiny_assistant.eval()
    for seed in range(3):
        ids = torch.randint(3, 120, (1, 12), generator=torch.Generator().manual_seed(seed))
        ref = generate_greedy(target, ids, 24)
        stats = SpecStats()
        with count_acceptance(stats):
            spec = generate_greedy(target, ids, 24, assistant=asst, num_assistant_tokens=3)
        n = min(ref.shape[1], spec.shape[1])
        assert torch.equal(ref[:, :n], spec[:, :n])
        assert stats.cycles > 0 and stats.proposed >= stats.accepted
