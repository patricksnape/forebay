"""Token pipelines: forebay.index.tokens over Megatron, NumPy, datatrove and raw files, and Pipeline.tokens."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

import forebay


def _megatron(path: Path, ids: np.ndarray, docs: list[int]) -> None:
    """A Megatron .bin / .idx pair (index version 1) of `ids` split into documents of `docs` tokens."""
    path.with_suffix(".bin").write_bytes(ids.tobytes())
    code = {np.dtype(np.uint16): 8, np.dtype(np.int32): 4}[ids.dtype]
    lens = np.asarray(docs, np.int32)
    ptrs = np.concatenate([[0], np.cumsum(lens[:-1].astype(np.int64) * ids.itemsize)]).astype(np.int64)
    head = b"MMIDIDX\x00\x00" + struct.pack("<Q", 1) + bytes([code]) + struct.pack("<QQ", len(docs), len(docs) + 1)
    doc_idx = np.arange(len(docs) + 1, dtype=np.int64)
    path.with_suffix(".idx").write_bytes(head + lens.tobytes() + ptrs.tobytes() + doc_idx.tobytes())


def _stream(n: int, base: int) -> np.ndarray:
    return (base + np.arange(n)) % 60000


def test_megatron_windows_follow_the_plan_across_files(tmp_path: Path) -> None:
    root = tmp_path / "web"
    root.mkdir()
    ids = _stream(5000, 0).astype(np.uint16)
    _megatron(root / "a", ids[:2000], [1000, 1000])
    _megatron(root / "b", ids[2000:], [3000])
    ix = forebay.index.tokens(str(root), str(root / "*.bin"))
    assert ix.rows == 2
    plan = forebay.Plan(ix.dataset, global_batch_size=8, seed=3)
    pipe = forebay.Pipeline(plan).tokens(seq_len=64).to_numpy()
    windows = (5000 - 1) // 64
    assert pipe.steps_per_epoch(0) == -(-windows // 8)
    seen = set()
    for step, b in pipe.epoch(0):
        t = np.asarray(b["tokens"])
        assert t.shape == (8, 65) and t.dtype == np.int32
        for row, w in zip(t, b["window"]):
            start = int(w) * 64
            np.testing.assert_array_equal(row, ids[start:start + 65].astype(np.int32))
            seen.add(int(w))
    assert len(seen) >= windows - 8  # (every window once, bar the last step's carry into epoch 1)


@pytest.mark.parametrize("fmt", ["numpy", "raw", "datatrove"])
def test_other_formats_index_in_place(tmp_path: Path, fmt: str) -> None:
    ids = _stream(3000, 7).astype(np.uint32)
    if fmt == "numpy":
        np.save(tmp_path / "x.npy", ids)
        ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "*.npy"))
    else:
        name = "x.ds" if fmt == "datatrove" else "x.tok"
        (tmp_path / name).write_bytes(ids.tobytes())
        with pytest.raises(ValueError, match="dtype="):
            forebay.index.tokens(str(tmp_path), str(tmp_path / name),
                                 format=None if fmt == "datatrove" else forebay.index.TokenFormat.RAW)
        ix = forebay.index.tokens(str(tmp_path), str(tmp_path / name), dtype=forebay.DType.UINT32,
                                  format=None if fmt == "datatrove" else forebay.index.TokenFormat.RAW)
    plan = forebay.Plan(ix.dataset, global_batch_size=4, seed=0, shuffle=forebay.Shuffle.NONE)
    _, b = next(iter(forebay.Pipeline(plan).tokens(seq_len=10).to_numpy()))
    np.testing.assert_array_equal(np.asarray(b["tokens"]), np.stack([ids[i * 10:i * 10 + 11] for i in range(4)]))


def test_pieces_split_large_files_into_one_stream(tmp_path: Path) -> None:
    ids = _stream(1 << 19, 0).astype(np.int32)  # 2 MiB: two pieces of 1 MiB
    np.save(tmp_path / "big.npy", ids)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "big.npy"), piece_mb=1)
    assert ix.rows == 2
    plan = forebay.Plan(ix.dataset, global_batch_size=2, seed=0, shuffle=forebay.Shuffle.NONE)
    pipe = forebay.Pipeline(plan).tokens(seq_len=1000).to_numpy()
    # The window that crosses the pieces (tokens 262000 .. 263000) is whole.
    step = 262 // 2
    for s, b in pipe.steps():
        if s == step:
            break
    t = np.asarray(b["tokens"])
    np.testing.assert_array_equal(t[0], ids[262000:263001])
    assert list(b["row"]) == [0, 1]


def test_mixture_blends_sources_by_proportion(tmp_path: Path) -> None:
    for corpus, n, base in (("web", 40_000, 0), ("code", 3000, 100_000)):
        (tmp_path / corpus).mkdir()
        ids = (base + np.arange(n)).astype(np.uint32)
        for k, part in enumerate(np.array_split(ids, 3)):  # (several files per corpus: a category with repeats)
            np.save(tmp_path / corpus / f"{k}.npy", part)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "**/*.npy"),
                              path=forebay.index.Template("{corpus}/**"))
    plan = forebay.Plan(ix.dataset, global_batch_size=64, seed=1,
                        weights=forebay.Mixture("corpus", proportion={"code": 0.25}),
                        shuffle=forebay.Blocks(8, 4))
    pipe = forebay.Pipeline(plan).tokens(seq_len=32).to_numpy()
    code = forebay.attributes(ix.dataset).names["corpus"].index("code")
    counts = np.zeros(2)
    for step, b in pipe.steps():
        t = np.asarray(b["tokens"])
        is_code = t[:, 0] >= 100_000
        src = np.asarray(b["source"])
        assert ((src == code) == is_code).all()  # (codes follow the attribute's sorted values)
        counts += np.bincount(is_code, minlength=2)
        if step == 63:
            break
    assert counts[1] / counts.sum() == pytest.approx(0.25, abs=0.01)


def test_resume_continues_the_same_windows(tmp_path: Path) -> None:
    np.save(tmp_path / "x.npy", _stream(20_000, 0).astype(np.uint16))
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "x.npy"))
    plan = forebay.Plan(ix.dataset, global_batch_size=4, seed=5, shuffle=forebay.Blocks(16, 2))
    pipe = forebay.Pipeline(plan).tokens(seq_len=50).to_numpy()
    full = []
    for step, b in pipe.steps():
        full.append(np.asarray(b["tokens"]).copy())
        if step == 9:
            state = pipe.state_dict()
        if step == 19:
            break
    again = forebay.Pipeline(plan).tokens(seq_len=50).to_numpy()
    again.load_state_dict(state)
    for step, b in again.steps():
        np.testing.assert_array_equal(np.asarray(b["tokens"]), full[step])
        if step == 19:
            break


def test_plan_settings_that_do_not_apply_raise(tmp_path: Path) -> None:
    np.save(tmp_path / "x.npy", _stream(2000, 0).astype(np.uint16))
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "x.npy"))
    with pytest.raises(ValueError, match="Runs"):
        forebay.Pipeline(forebay.Plan(ix.dataset, global_batch_size=4, shuffle=forebay.Runs(2))).tokens(8).to_numpy()
    with pytest.raises(ValueError, match="Mixture"):
        forebay.Pipeline(forebay.Plan(ix.dataset, global_batch_size=4, weights=forebay.Weight("first_token"))
                         ).tokens(8).to_numpy()
