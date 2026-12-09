

from gemma4_mtp.architecture_audit import _TC
from gemma4_mtp.kv_capture import discover_kv_producers


def test_real_layout_gives_46_and_47():
    types = (["sliding_attention"] * 5 + ["full_attention"]) * 8
    tc = _TC({"layer_types": types, "num_hidden_layers": 48})
    assert discover_kv_producers(tc).layers == {"sliding_attention": 46, "full_attention": 47}


def test_tiny_matches_library_store_modes(tiny_models):
    target, _ = tiny_models
    tc = target.config.get_text_config()
    prod = discover_kv_producers(tc).layers  # also cross-checks kv_sharing_modes internally
    assert prod == {"sliding_attention": 3 + 1, "full_attention": 5}
    assert [i for i, m in enumerate(tc.kv_sharing_modes) if m == "store"] == [4, 5]


def test_producers_follow_config_not_constants():
    tc = _TC({"layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
              "num_hidden_layers": 4, "num_kv_shared_layers": 2})
    assert discover_kv_producers(tc).layers == {"sliding_attention": 0, "full_attention": 1}


def test_assistant_shapes(tiny_models):
    _, a = tiny_models
    assert a.pre_projection.weight.shape == (32, 2 * 64)
    assert a.post_projection.weight.shape == (64, 32)
    assert a.config.use_ordered_embeddings is False
    assert a.lm_head.weight.data_ptr() == a.model.embed_tokens.weight.data_ptr()  # tied
