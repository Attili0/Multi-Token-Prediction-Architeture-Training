"""Running metric aggregation."""

from __future__ import annotations

from collections import defaultdict

import torch


class MeanTracker:
    """Weighted running means of scalars and fixed-size vectors, optionally per group."""

    def __init__(self) -> None:
        self._sum: dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros(()))
        self._n: dict[str, float] = defaultdict(float)

    def update(self, name: str, value, n: float = 1.0) -> None:
        v = torch.as_tensor(value, dtype=torch.float64).detach().cpu()
        if name not in self._sum or self._sum[name].shape != v.shape:
            self._sum[name] = torch.zeros_like(v)
        self._sum[name] += v * n
        self._n[name] += n

    def mean(self, name: str):
        return self._sum[name] / max(self._n[name], 1e-12)

    def as_dict(self) -> dict:
        out = {}
        for k in self._sum:
            m = self.mean(k)
            out[k] = m.item() if m.dim() == 0 else m.tolist()
        return out

    def reset(self) -> None:
        self._sum.clear()
        self._n.clear()
