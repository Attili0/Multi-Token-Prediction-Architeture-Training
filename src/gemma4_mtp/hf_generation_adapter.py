"""Transformers-side speculative generation with acceptance accounting (greedy equivalence tests)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import torch


@dataclass
class SpecStats:
    cycles: int = 0
    proposed: int = 0
    accepted: int = 0
    accepted_by_pos: dict[int, int] = field(default_factory=dict)
    proposed_by_pos: dict[int, int] = field(default_factory=dict)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / max(self.proposed, 1)

    @property
    def mean_accepted_per_cycle(self) -> float:
        return self.accepted / max(self.cycles, 1)

    def as_dict(self) -> dict:
        return {
            "cycles": self.cycles, "proposed": self.proposed, "accepted": self.accepted,
            "acceptance_rate": self.acceptance_rate, "mean_accepted_per_cycle": self.mean_accepted_per_cycle,
            "acceptance_by_position": {
                p: self.accepted_by_pos.get(p, 0) / max(self.proposed_by_pos.get(p, 0), 1)
                for p in sorted(self.proposed_by_pos)
            },
        }


@contextmanager
def count_acceptance(stats: SpecStats):
    """Patch the official generator's ``update_candidate_strategy`` to record matches per cycle."""
    from transformers.generation import candidate_generator as cg

    cls = cg.SinglePositionMultiTokenCandidateGenerator
    orig = cls.update_candidate_strategy

    def patched(self, input_ids, scores, num_matches):
        n_prop = int(self.num_assistant_tokens)
        stats.cycles += 1
        stats.proposed += n_prop
        stats.accepted += int(num_matches)
        for pos in range(1, n_prop + 1):
            stats.proposed_by_pos[pos] = stats.proposed_by_pos.get(pos, 0) + 1
            if pos <= num_matches:
                stats.accepted_by_pos[pos] = stats.accepted_by_pos.get(pos, 0) + 1
        return orig(self, input_ids, scores, num_matches)

    cls.update_candidate_strategy = patched
    try:
        yield stats
    finally:
        cls.update_candidate_strategy = orig


@torch.no_grad()
def generate_greedy(target, input_ids, max_new_tokens: int, assistant=None, num_assistant_tokens: int | None = None,
                    attention_mask=None):
    """Greedy generation, optionally speculative with the official MTP candidate generator."""
    kw = dict(max_new_tokens=max_new_tokens, do_sample=False, attention_mask=attention_mask)
    if assistant is not None:
        if num_assistant_tokens is not None:
            assistant.generation_config.num_assistant_tokens = num_assistant_tokens
        kw["assistant_model"] = assistant
    return target.generate(input_ids=input_ids, **kw)
