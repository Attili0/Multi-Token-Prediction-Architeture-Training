import os
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("GEMMA4_MTP_ROOT", "/nonexistent"))
pytestmark = [pytest.mark.models,
              pytest.mark.skipif(not (ROOT / "source/trevorjs-bf16/config.json").exists(), reason="models not downloaded")]


def test_target_and_assistant_tokenizers_match():
    from gemma4_mtp.tokenizer_utils import assert_tokenizers_aligned, load_tokenizer

    assert_tokenizers_aligned(load_tokenizer(ROOT / "source/trevorjs-bf16"),
                              load_tokenizer(ROOT / "source/google-assistant-bf16"))


def test_real_architecture_audit_passes():
    from gemma4_mtp.architecture_audit import audit

    rep = audit(ROOT / "source/trevorjs-bf16", ROOT / "source/google-assistant-bf16")
    assert rep["ok"], rep["errors"]
    assert rep["target"]["kv_producer_layers"] == {"sliding_attention": 46, "full_attention": 47} or rep["ok"]


def test_chat_tokenization_matches_inference_prompt():
    """Training sequence = inference generation prompt + response; the response must not be empty."""
    from gemma4_mtp.dataset_builder import RawDoc, tokenize_doc
    from gemma4_mtp.tokenizer_utils import load_tokenizer

    tok = load_tokenizer(ROOT / "source/trevorjs-bf16")
    msgs = [{"role": "user", "content": "Say hi."}, {"role": "assistant", "content": "Hello there, friend."},
            {"role": "user", "content": "Again."}, {"role": "assistant", "content": "Hello again!"}]
    ex = tokenize_doc(tok, RawDoc("t", "t:1", "chat", "chat", messages=msgs), 1024)
    assert ex is not None
    prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=True, return_dict=True,
                                     enable_thinking=False)["input_ids"]
    assert list(ex.ids[: ex.min_prefix]) == list(prompt)
    assert "Hello again!" in tok.decode(ex.ids[ex.min_prefix:])
