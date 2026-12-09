"""Tiny random Gemma4Unified target/assistant pair (CPU, fp32) mirroring the real KV contract."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("GEMMA4_MTP_ROOT", "/tmp/gemma4-test-root")
os.environ["GEMMA4_THERMAL"] = "off"  # tests run without the Windows thermal guard

VOCAB, T_HID, A_HID = 128, 64, 32


def _text_cfg(hidden, layer_types, n_shared=0, inter=128):
    from transformers import Gemma4UnifiedTextConfig

    return Gemma4UnifiedTextConfig(
        vocab_size=VOCAB, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=len(layer_types),
        num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16,
        global_head_dim=32, layer_types=layer_types, sliding_window=8, attention_k_eq_v=True,
        num_kv_shared_layers=n_shared, hidden_size_per_layer_input=0, vocab_size_per_layer_input=0,
        max_position_embeddings=256, final_logit_softcapping=30.0, pad_token_id=0, bos_token_id=2, eos_token_id=1,
    )


@pytest.fixture(scope="session")
def tiny_models():
    from transformers import Gemma4UnifiedAssistantConfig, Gemma4UnifiedAssistantForCausalLM, Gemma4UnifiedForCausalLM

    torch.manual_seed(0)
    tcfg = _text_cfg(T_HID, ["sliding_attention", "sliding_attention", "full_attention",
                             "sliding_attention", "sliding_attention", "full_attention"])
    target = Gemma4UnifiedForCausalLM(tcfg).eval()
    acfg_text = _text_cfg(A_HID, ["sliding_attention"] * 3 + ["full_attention"], n_shared=4, inter=64)
    acfg = Gemma4UnifiedAssistantConfig(text_config=acfg_text, backbone_hidden_size=T_HID)
    assistant = Gemma4UnifiedAssistantForCausalLM(acfg)
    for p in target.parameters():
        p.requires_grad_(False)
    return target, assistant


@pytest.fixture()
def tiny_assistant(tiny_models):
    import copy

    return copy.deepcopy(tiny_models[1])
