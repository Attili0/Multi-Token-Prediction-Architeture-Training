"""Corpus construction: source adapters, deterministic split, tokenization, on-policy continuation."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .data import Example, TokenStore

log = logging.getLogger(__name__)

# source name -> (repo_id, hf config name, split, kind, domain)
SOURCES: dict[str, dict] = {
    "fineweb_edu_en": dict(repo="HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", kind="text", domain="en_web"),
    "wikipedia_en": dict(repo="wikimedia/wikipedia", name="20231101.en", split="train", kind="text", domain="en_wiki"),
    "wikipedia_pt": dict(repo="wikimedia/wikipedia", name="20231101.pt", split="train", kind="text", domain="pt"),
    "ultrachat": dict(repo="HuggingFaceH4/ultrachat_200k", name=None, split="train_sft", kind="chat", domain="chat"),
    "codefeedback": dict(repo="m-a-p/CodeFeedback-Filtered-Instruction", name=None, split="train", kind="chat", domain="code"),
}
MAX_DOC_CHARS = 12_000


@dataclass
class RawDoc:
    source: str
    doc_id: str
    kind: str
    domain: str
    text: str | None = None
    messages: list[dict] | None = None


def split_of(doc_id: str, val_fraction: float, test_fraction: float) -> str:
    """Deterministic split by hash of the *document id*: no document can span splits."""
    h = int(hashlib.sha256(doc_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_fraction:
        return "test"
    if h < test_fraction + val_fraction:
        return "val"
    return "train"


def doc_id_for(source: str, row_id: str | None, payload: str) -> str:
    return f"{source}:{row_id or hashlib.sha256(payload.encode()).hexdigest()[:20]}"


def row_to_doc(source: str, row: dict) -> RawDoc | None:
    spec = SOURCES[source]
    if spec["kind"] == "text":
        text = (row.get("text") or "").strip()
        if len(text) < 400:
            return None
        return RawDoc(source, doc_id_for(source, str(row.get("id") or row.get("url") or ""), text[:2000]),
                      "text", spec["domain"], text=text[:MAX_DOC_CHARS])
    if source == "ultrachat":
        msgs = [m for m in row["messages"] if m.get("content")]
        if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
            return None
        return RawDoc(source, doc_id_for(source, str(row.get("prompt_id")), msgs[0]["content"]),
                      "chat", spec["domain"], messages=msgs)
    if source == "codefeedback":
        q, a = row.get("query"), row.get("answer")
        if not q or not a:
            return None
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        return RawDoc(source, doc_id_for(source, None, q), "chat", spec["domain"], messages=msgs)
    return None


def stream_source(source: str) -> Iterator[RawDoc]:
    """Stream a dataset (never downloads whole big datasets)."""
    from datasets import load_dataset

    spec = SOURCES[source]
    kwargs = {"split": spec["split"], "streaming": True}
    ds = load_dataset(spec["repo"], spec["name"], **kwargs) if spec["name"] else load_dataset(spec["repo"], **kwargs)
    for row in ds:
        d = row_to_doc(source, row)
        if d is not None:
            yield d


def read_raw_shard(path: str | Path) -> Iterator[RawDoc]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield RawDoc(**json.loads(line))


def tokenize_doc(tokenizer, doc: RawDoc, max_len: int, enable_thinking: bool = False) -> Example | None:
    """Tokenize a raw document. Chat uses the model's own chat template (never manual concatenation)."""
    if doc.kind == "text":
        ids = tokenizer(doc.text, add_special_tokens=False)["input_ids"]
        bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        eos = [tokenizer.eos_token_id]
        ids = bos + ids[: max_len * 4] + eos  # document boundary tokens
        return Example(np.asarray(ids, dtype=np.int32), 1, doc.domain, "text", doc.doc_id)
    msgs = doc.messages
    kw = {"enable_thinking": enable_thinking}
    try:
        prompt = tokenizer.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=True, return_dict=True, **kw)["input_ids"]
        full = tokenizer.apply_chat_template(msgs, add_generation_prompt=False, tokenize=True, return_dict=True, **kw)["input_ids"]
    except Exception as e:  # noqa: BLE001 - template errors are data-specific; skip, count in manifest
        log.debug("chat template failed for %s: %s", doc.doc_id, e)
        return None
    # With enable_thinking=False the generation prompt ends with an empty thought block that the template does not
    # render inside an already-complete assistant turn. Inference sees `prompt` followed by the response tokens, so
    # the training sequence is `prompt + (response tokens exactly as the template renders them)`.
    prompt, full = list(prompt), list(full)
    i = 0
    while i < min(len(prompt), len(full)) and prompt[i] == full[i]:
        i += 1
    if len(prompt) - i > 8 or i == 0:
        return None  # prompts differ by more than the generation-prompt suffix: template not usable for this sample
    full = prompt + full[i:]
    if len(full) <= len(prompt) + 1 or len(full) > max_len * 4:
        return None
    return Example(np.asarray(full, dtype=np.int32), len(prompt), doc.domain, "chat", doc.doc_id)


def generate_on_policy(target, tokenizer, examples: list[Example], new_tokens: int, batch_size: int = 8,
                       seed: int = 0) -> list[Example]:
    """Replace the continuation of each example by one sampled from the target (on-policy text).

    Prefix = min_prefix-aware prompt (chat) or the first up-to-256 tokens (text).
    """
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)  # noqa: F841 - HF sampling uses global RNG
    torch.manual_seed(seed)
    out: list[Example] = []
    dev = next(target.parameters()).device
    pad = tokenizer.pad_token_id or 0
    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        prompts = [e.ids[: e.min_prefix] if e.kind == "chat" else e.ids[: min(len(e.ids) - 1, 256)] for e in chunk]
        width = max(len(p) for p in prompts)
        ids = torch.full((len(chunk), width), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), width), dtype=torch.long)
        for r, p in enumerate(prompts):  # left padding
            ids[r, width - len(p):] = torch.from_numpy(p.astype(np.int64))
            att[r, width - len(p):] = 1
        with torch.no_grad():
            gen = target.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=new_tokens,
                                  do_sample=True, temperature=1.0, top_k=64, top_p=0.95, pad_token_id=pad)
        for r, (e, p) in enumerate(zip(chunk, prompts, strict=True)):
            new = gen[r, width:].cpu().numpy()
            eos = np.nonzero(np.isin(new, [tokenizer.eos_token_id]))[0]
            if len(eos):
                new = new[: eos[0] + 1]
            out.append(Example(np.concatenate([p, new]).astype(np.int32), len(p) if e.kind == "chat" else 1,
                               e.domain, e.kind, e.doc_id + "#onpolicy"))
    return out


def build_stores(cfg: Config, tokenizer, raw_dir: Path, target=None, seed: int = 0) -> dict[str, TokenStore]:
    """Tokenize raw shards into train/val/test stores with a deterministic doc-level split."""
    rng = np.random.default_rng(seed)
    buckets: dict[str, list[Example]] = {"train": [], "val": [], "test": []}
    stats: dict[str, dict] = {}
    for source in cfg.corpus.proportions:
        shard = raw_dir / source / "docs.jsonl"
        if not shard.exists():
            raise FileNotFoundError(f"missing raw shard {shard}; run scripts/gemma4/download_datasets.py first")
        budget = cfg.corpus.proportions[source] * cfg.corpus.target_tokens
        used, skipped, n = 0, 0, 0
        for doc in read_raw_shard(shard):
            if used >= budget:
                break
            for think in (cfg.corpus.chat_thinking_modes if doc.kind == "chat" else [False]):
                ex = tokenize_doc(tokenizer, doc, cfg.training.max_sequence_length, think)
                if ex is None:
                    skipped += 1
                    continue
                buckets[split_of(doc.doc_id, cfg.corpus.val_fraction, cfg.corpus.test_fraction)].append(ex)
                used += len(ex.ids)
                n += 1
        stats[source] = {"docs": n, "tokens": used, "skipped": skipped, "budget": int(budget)}
    if target is not None and cfg.corpus.on_policy_fraction > 0:
        tr = buckets["train"]
        k = int(len(tr) * cfg.corpus.on_policy_fraction)
        idx = rng.choice(len(tr), size=k, replace=False)
        gen = generate_on_policy(target, tokenizer, [tr[i] for i in idx], cfg.corpus.on_policy_new_tokens)
        keep = set(int(i) for i in idx)
        buckets["train"] = [e for i, e in enumerate(tr) if i not in keep] + gen
        stats["_on_policy"] = {"replaced": k, "new_tokens": cfg.corpus.on_policy_new_tokens}
    for name in buckets:
        order = rng.permutation(len(buckets[name]))
        buckets[name] = [buckets[name][i] for i in order]
    train_docs = {e.doc_id.split("#")[0] for e in buckets["train"]}
    leaked = train_docs & {e.doc_id for e in buckets["val"] + buckets["test"]}
    if leaked:
        raise AssertionError(f"train/eval contamination: {len(leaked)} docs")
    stores = {k: TokenStore.build(v) for k, v in buckets.items()}
    stores["_stats"] = stats  # type: ignore[assignment]
    return stores
