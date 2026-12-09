"""Tokenized corpus storage (numpy, no pickle) and the deterministic batch sampler."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .io_utils import sha256_file, write_json_atomic


@dataclass
class Example:
    ids: np.ndarray  # int32 tokens (prompt + continuation)
    min_prefix: int  # smallest valid prefix length (chat: end of generation prompt; text: 1)
    domain: str
    kind: str  # "text" | "chat"
    doc_id: str


class TokenStore:
    """Flat int32 token array + offsets, written/read as .npz without pickle."""

    def __init__(self, tokens, offsets, min_prefix, domain_idx, kind_idx, doc_ids, domains, kinds):
        self.tokens, self.offsets = tokens, offsets
        self.min_prefix, self.domain_idx, self.kind_idx = min_prefix, domain_idx, kind_idx
        self.doc_ids, self.domains, self.kinds = doc_ids, domains, kinds

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> Example:
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return Example(
            self.tokens[a:b],
            int(self.min_prefix[i]),
            self.domains[int(self.domain_idx[i])],
            self.kinds[int(self.kind_idx[i])],
            str(self.doc_ids[i]),
        )

    @property
    def total_tokens(self) -> int:
        return int(self.offsets[-1])

    @classmethod
    def build(cls, examples: list[Example]) -> TokenStore:
        domains = sorted({e.domain for e in examples})
        kinds = ["text", "chat"]
        lens = np.array([len(e.ids) for e in examples], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lens)])
        tokens = (
            np.concatenate([e.ids.astype(np.int32) for e in examples]) if examples else np.zeros(0, np.int32)
        )
        return cls(
            tokens,
            offsets,
            np.array([e.min_prefix for e in examples], dtype=np.int32),
            np.array([domains.index(e.domain) for e in examples], dtype=np.int16),
            np.array([kinds.index(e.kind) for e in examples], dtype=np.int8),
            np.array([e.doc_id for e in examples], dtype="U64"),
            domains,
            kinds,
        )

    def save(self, path: str | Path) -> dict:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(
            tmp,
            tokens=self.tokens,
            offsets=self.offsets,
            min_prefix=self.min_prefix,
            domain_idx=self.domain_idx,
            kind_idx=self.kind_idx,
            doc_ids=self.doc_ids,
            domains=np.array(self.domains, dtype="U64"),
            kinds=np.array(self.kinds, dtype="U16"),
        )
        tmp.replace(path)
        return {"path": str(path), "sha256": sha256_file(path), "examples": len(self), "tokens": self.total_tokens}

    @classmethod
    def load(cls, path: str | Path) -> TokenStore:
        z = np.load(path, allow_pickle=False)
        return cls(
            z["tokens"], z["offsets"], z["min_prefix"], z["domain_idx"], z["kind_idx"], z["doc_ids"],
            [str(x) for x in z["domains"]], [str(x) for x in z["kinds"]],
        )


def write_manifest(path: str | Path, manifest: dict) -> None:
    write_json_atomic(path, manifest)


def read_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class BatchSampler:
    """Deterministic infinite sampler of equal-length (t + 1 + horizon) batches.

    Every batch shares one ``prefix_len`` so no padding is required and no future
    token can leak through masks. Samples are left-truncated to the batch's common
    prefix length, which only shortens context.
    """

    def __init__(
        self,
        store: TokenStore,
        horizon: int,
        context_lengths: list[int],
        max_sequence_length: int,
        micro_batch_size: int,
        seed: int,
        domain_weights: dict[str, float] | None = None,
    ) -> None:
        self.store, self.h = store, horizon
        self.ctx = [c for c in context_lengths if c + horizon <= max_sequence_length + horizon]
        self.mb = micro_batch_size
        self.rng = np.random.default_rng(seed)
        lens = np.diff(store.offsets)
        self.valid = np.nonzero(lens >= store.min_prefix + horizon + 1)[0]
        if len(self.valid) == 0:
            raise ValueError("no example is long enough for the requested horizon")
        w = np.ones(len(self.valid))
        if domain_weights:
            for k, i in enumerate(self.valid):
                w[k] = domain_weights.get(store.domains[int(store.domain_idx[i])], 1.0)
        self.p = w / w.sum()

    def state(self) -> dict:
        return {"rng": self.rng.bit_generator.state}

    def load_state(self, st: dict) -> None:
        self.rng.bit_generator.state = st["rng"]

    def _one(self, ctx: int) -> tuple[np.ndarray, int, str]:
        """Sample (window_ids, prefix_len, domain); window length = prefix_len + horizon."""
        i = int(self.rng.choice(self.valid, p=self.p))
        ex = self.store[i]
        n = len(ex.ids)
        if ex.kind == "text":
            p = min(ctx, n - self.h - 1)
            start = int(self.rng.integers(0, n - self.h - 1 - p + 1))
        else:  # chat: newest-token index t anywhere inside the response region (t >= prompt length)
            cut = int(self.rng.integers(max(ex.min_prefix, 1), n - self.h))
            p = min(ctx, cut)
            start = cut - p
        return ex.ids[start : start + p + 1 + self.h], p, ex.domain

    def next(self) -> tuple[torch.Tensor, int, list[str]]:
        ctx = int(self.rng.choice(self.ctx))
        items = [self._one(ctx) for _ in range(self.mb)]
        common = min(p for _, p, _ in items)
        rows = [ids[len(ids) - (common + 1 + self.h) :] for ids, _, _ in items]
        batch = torch.from_numpy(np.stack(rows).astype(np.int64))
        return batch, common, [d for _, _, d in items]


class SequenceSampler:
    """Deterministic sampler of one sequence per call plus K drafting positions ``ts`` inside it.

    All K windows share a single frozen-target forward (see ``teacher_forward_multi``). Chat examples keep their
    start (prompt) and place ``t`` in the response region; text examples are windowed at random with a BOS
    prepended when truncated from the left.
    """

    def __init__(self, store: TokenStore, horizon: int, max_len: int, k: int, seed: int,
                 domain_weights: dict[str, float] | None = None, bos_id: int = 2) -> None:
        self.store, self.h, self.max_len, self.k, self.bos = store, horizon, max_len, k, bos_id
        self.rng = np.random.default_rng(seed)
        lens = np.diff(store.offsets)
        self.valid = np.nonzero(lens >= np.maximum(store.min_prefix, 1) + horizon + 1)[0]
        if len(self.valid) == 0:
            raise ValueError("no example is long enough for the requested horizon")
        w = np.ones(len(self.valid))
        if domain_weights:
            for j, i in enumerate(self.valid):
                w[j] = domain_weights.get(store.domains[int(store.domain_idx[i])], 1.0)
        self.p = w / w.sum()

    def state(self) -> dict:
        return {"rng": self.rng.bit_generator.state}

    def load_state(self, st: dict) -> None:
        self.rng.bit_generator.state = st["rng"]

    def window(self, i: int) -> tuple[np.ndarray, int]:
        """(ids, lowest valid t) for example i, at most ``max_len`` tokens."""
        ex = self.store[i]
        n, lo = len(ex.ids), max(ex.min_prefix, 1)
        if n <= self.max_len:
            return ex.ids, lo
        if ex.kind == "chat" and lo + self.h + 1 <= self.max_len:
            return ex.ids[: self.max_len], lo
        start = int(self.rng.integers(0, n - self.max_len + 1))
        ids = np.concatenate([[self.bos], ex.ids[start + 1 : start + self.max_len]]).astype(np.int32)
        return ids, 1

    def choose_ts(self, length: int, lo: int, k: int) -> list[int]:
        cand = np.arange(lo, length - self.h)  # t + 1 + h <= length
        if len(cand) == 0:
            raise ValueError("sequence too short")
        return sorted(int(x) for x in self.rng.choice(cand, size=min(k, len(cand)), replace=False))

    def next(self) -> tuple[torch.Tensor, list[int], str]:
        i = int(self.rng.choice(self.valid, p=self.p))
        ids, lo = self.window(i)
        ts = self.choose_ts(len(ids), lo, self.k)
        return torch.from_numpy(ids.astype(np.int64))[None], ts, self.store.domains[int(self.store.domain_idx[i])]
