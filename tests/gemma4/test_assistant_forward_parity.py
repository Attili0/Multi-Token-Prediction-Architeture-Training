"""Our draft_one_step must reproduce the argument-for-argument call of the official generator.

Measured contract: prompt length P, target samples x_P. First draft call = (embed(x_P), hidden[P-1], KV len P,
position_ids [[P]])."""

import torch

from gemma4_mtp.assistant_runner import draft_one_step, prefix_position_ids
from gemma4_mtp.kv_capture import crop_kv


def test_first_step_matches_official_generator(tiny_models, tiny_assistant):
    target, _ = tiny_models
    asst = tiny_assistant.eval()
    ids = torch.randint(3, 120, (1, 14), generator=torch.Generator().manual_seed(3))
    captured = {}

    def pre(mod, args, kwargs):
        captured.setdefault("kwargs", kwargs)

    def post(mod, args, kwargs, out):
        captured.setdefault("out", out)

    h1 = asst.register_forward_pre_hook(pre, with_kwargs=True)
    h2 = asst.register_forward_hook(post, with_kwargs=True)
    asst.generation_config.num_assistant_tokens = 3
    with torch.no_grad():
        target.generate(input_ids=ids, max_new_tokens=6, do_sample=False, assistant_model=asst)
    h1.remove(); h2.remove()
    assert "kwargs" in captured, "assistant was never called by generate()"

    # Independent reconstruction from the prompt only.
    with torch.no_grad():
        o = target(input_ids=ids, output_hidden_states=True, return_shared_kv_states=True, use_cache=False)
    p = ids.shape[1]
    kv = crop_kv(o.shared_kv_states, p)
    last_h = o.hidden_states[-1][:, -1:]
    x_p = o.logits[:, -1:].argmax(-1)  # newest sampled token x_P (greedy), independent of generate()
    emb = target.get_input_embeddings()(x_p)
    ref_inputs = torch.cat([emb, last_h], dim=-1)
    cap = captured["kwargs"]
    torch.testing.assert_close(cap["inputs_embeds"], ref_inputs, rtol=1e-5, atol=1e-5)
    assert torch.equal(cap["position_ids"], prefix_position_ids(1, p, "cpu"))
    for t in kv:
        torch.testing.assert_close(cap["shared_kv_states"][t][0], kv[t][0], rtol=1e-5, atol=1e-5)

    with torch.no_grad():
        mine = draft_one_step(asst, target.get_input_embeddings(), x_p, last_h, kv,
                              torch.ones(1, p, dtype=torch.long), prefix_position_ids(1, p, "cpu"))
    torch.testing.assert_close(mine.logits, captured["out"].logits, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(mine.projected_hidden, captured["out"].last_hidden_state, rtol=1e-4, atol=1e-4)
    assert mine.projected_hidden.shape[-1] == 64 and mine.logits.argmax(-1).shape == (1, 1)
