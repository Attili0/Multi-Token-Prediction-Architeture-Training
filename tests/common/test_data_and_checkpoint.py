import numpy as np
import torch

from gemma4_mtp.checkpointing import latest_checkpoint, load_trainer_state, save_checkpoint
from gemma4_mtp.data import BatchSampler, Example, TokenStore
from gemma4_mtp.dataset_builder import split_of


def _store(n=40):
    rng = np.random.default_rng(0)
    ex = []
    for i in range(n):
        kind = "chat" if i % 2 else "text"
        ex.append(Example(rng.integers(3, 100, size=int(rng.integers(60, 200))).astype(np.int32),
                          10 if kind == "chat" else 1, "code" if kind == "chat" else "en", kind, f"d{i}"))
    return TokenStore.build(ex)


def test_sampler_shapes_alignment_and_determinism():
    st = _store()
    a = BatchSampler(st, 4, [16, 32], 64, 3, seed=1)
    b = BatchSampler(st, 4, [16, 32], 64, 3, seed=1)
    for _ in range(20):
        ia, pa, _ = a.next()
        ib, pb, _ = b.next()
        assert torch.equal(ia, ib) and pa == pb
        assert ia.shape == (3, pa + 1 + 4) and pa >= 1


def test_store_roundtrip_no_pickle(tmp_path):
    st = _store()
    st.save(tmp_path / "s.npz")
    st2 = TokenStore.load(tmp_path / "s.npz")
    assert len(st2) == len(st) and np.array_equal(st2[3].ids, st[3].ids) and st2[3].kind == st[3].kind


def test_split_is_deterministic_and_doc_level():
    assert split_of("x:1", .1, .1) == split_of("x:1", .1, .1)
    counts = {s: 0 for s in ("train", "val", "test")}
    for i in range(5000):
        counts[split_of(f"s:{i}", .02, .02)] += 1
    assert 40 < counts["val"] < 180 and 40 < counts["test"] < 180


def test_checkpoint_roundtrip_and_resume(tmp_path, tiny_assistant):
    asst = tiny_assistant
    opt = torch.optim.AdamW(asst.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    save_checkpoint(tmp_path, 5, asst, opt, sch, {"tokens_seen": 99}, {"x": 1})
    ck = latest_checkpoint(tmp_path)
    assert ck is not None and ck.name == "step-0000005" and not list(tmp_path.glob("*.tmp"))
    st = load_trainer_state(ck, opt, sch)
    assert st["step"] == 5 and st["meta"]["tokens_seen"] == 99
