"""Tokenizer alignment checks between target, assistant and GGUF-side expectations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def tokenizer_fingerprint(tokenizer) -> dict:
    vocab = tokenizer.get_vocab()
    blob = json.dumps(sorted(vocab.items()), ensure_ascii=False).encode()
    return {
        "vocab_size": len(vocab),
        "len": len(tokenizer),
        "vocab_sha256": hashlib.sha256(blob).hexdigest(),
        "special_ids": {
            "bos": tokenizer.bos_token_id,
            "eos": tokenizer.eos_token_id,
            "pad": tokenizer.pad_token_id,
            "unk": tokenizer.unk_token_id,
        },
        "all_special_ids": sorted(tokenizer.all_special_ids),
    }


def assert_tokenizers_aligned(a, b, names: tuple[str, str] = ("target", "assistant")) -> dict:
    fa, fb = tokenizer_fingerprint(a), tokenizer_fingerprint(b)
    if fa["vocab_sha256"] != fb["vocab_sha256"] or fa["special_ids"] != fb["special_ids"]:
        raise AssertionError(f"tokenizer mismatch between {names[0]} and {names[1]}: {fa} vs {fb}")
    return fa


def load_tokenizer(path: str | Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path))
