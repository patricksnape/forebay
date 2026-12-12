"""Token pipelines: forebay.index.tokens over Megatron, NumPy, datatrove and raw files, and Pipeline.tokens."""

from __future__ import annotations

import dataclasses
import struct
from pathlib import Path
from typing import Any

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
        assert t.shape == (8, 65) and t.dtype == np.int64
        for row, w in zip(t, b["window"]):
            start = int(w) * 64
            np.testing.assert_array_equal(row, ids[start:start + 65].astype(np.int64))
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
        for k, part in enumerate(np.array_split(ids, 3)):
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


def _starts(cu: np.ndarray, b: int, seq: int) -> list[int]:
    """Window `b`'s segment starts (relative to it) from the batch's cu_seqlens."""
    return [int(x) - b * seq for x in cu if b * seq <= x < (b + 1) * seq]


def _boundaries(tokens: np.ndarray, ends: set[int], window: int, seq: int) -> list[int]:
    """The segment starts the plan's documents put in one window: 0, then each document end inside its inputs."""
    t0 = window * seq
    return [0] + sorted(e - t0 for e in ends if t0 < e < t0 + seq)


def test_megatron_documents_give_cu_seqlens_segments_and_positions(tmp_path: Path) -> None:
    ids = _stream(6000, 0).astype(np.uint16)
    # File a: documents of 300, 900, 800 tokens; file b: one of 4000 (its start ends a's last document).
    _megatron(tmp_path / "a", ids[:2000], [300, 900, 800])
    _megatron(tmp_path / "b", ids[2000:], [4000])
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "*.bin"))
    plan = forebay.Plan(ix.dataset, global_batch_size=8, seed=4)
    docs = forebay.Documents(cu_seqlens=True, segment_ids=True, position_ids=True)
    pipe = forebay.Pipeline(plan).tokens(seq_len=128, documents=docs).to_numpy()
    ends = {300, 1200, 2000}
    for step, b in pipe.steps():
        cu = np.asarray(b["cu_seqlens"])
        assert cu[0] == 0 and cu[-1] == 8 * 128 and (np.diff(cu) > 0).all()
        assert b["max_seqlen"] == int(np.diff(cu).max())
        for slot, w in enumerate(b["window"]):
            want = _boundaries(ids, ends, int(w), 128)
            assert _starts(cu, slot, 128) == want
            seg, pos = np.asarray(b["segment_ids"])[slot], np.asarray(b["position_ids"])[slot]
            for k, a in enumerate(want):
                z = want[k + 1] if k + 1 < len(want) else 128
                assert (seg[a:z] == k).all() and (pos[a:z] == np.arange(z - a)).all()
        if step == 40:
            break


def test_datatrove_index_and_eos_give_document_ends(tmp_path: Path) -> None:
    ids = _stream(3000, 1).astype(np.uint32)
    ids[[499, 1799]] = 0  # eos ids: documents also end after them
    (tmp_path / "x.ds").write_bytes(ids.tobytes())
    (tmp_path / "x.ds.index").write_bytes(np.asarray([1000, 3000], np.uint64).tobytes())
    (tmp_path / "x.ds.metadata").write_text("gpt2|4\n3000\n3K")
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "x.ds"))  # (dtype from the metadata)
    plan = forebay.Plan(ix.dataset, global_batch_size=4, seed=0, shuffle=forebay.Shuffle.NONE)
    for eos, ends in ((None, {1000}), (0, {500, 1000, 1800})):
        docs = forebay.Documents(cu_seqlens=True, eos=eos)
        pipe = forebay.Pipeline(plan).tokens(seq_len=100, documents=docs).to_numpy()
        for step, b in pipe.steps():
            cu = np.asarray(b["cu_seqlens"])
            for slot, w in enumerate(b["window"]):
                assert _starts(cu, slot, 100) == _boundaries(ids, ends, int(w), 100), (eos, int(w))
            if step == 7:
                break


def test_fim_rewrites_documents_deterministically(tmp_path: Path) -> None:
    ids = (1000 + _stream(50_000, 0) % 30_000).astype(np.uint16)
    ids[::200] = 1  # eos every 200 ids
    np.save(tmp_path / "x.npy", ids)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "x.npy"))
    plan = forebay.Plan(ix.dataset, global_batch_size=8, seed=2)
    fim = forebay.FIM(rate=0.5, prefix_id=10, middle_id=11, suffix_id=12, spm_rate=0.5, eos=1)

    def batches() -> list[np.ndarray]:
        pipe = forebay.Pipeline(plan).tokens(seq_len=256, fim=fim).to_numpy()
        out = []
        for step, b in pipe.steps():
            out.append(np.asarray(b["tokens"]).copy())
            if step == 9:
                return out
        return out

    first, again = batches(), batches()
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a, b)
    t = np.concatenate(first)
    p, s, m = ((t == x).sum(axis=1) for x in (10, 11 + 1, 11))  # prefix, suffix, middle sentinels per window
    # Every rewrite holds one of each, in P..S..M or P S..M order; only a window's last rewrite can be cut short.
    assert (p >= s).all() and (s >= m).all() and (p - m <= 1).all()
    segments = (t == 1).sum() + len(t)  # (each eos ends a segment; each window starts one)
    assert 0.3 < p.sum() / segments < 0.7, (p.sum(), segments)
    # Every id is the corpus's or a sentinel.
    assert np.isin(t, np.concatenate([np.unique(ids), [10, 11, 12]])).all()


def _words() -> object:
    """A word-level tokenizer over a 100-word vocabulary (no download): `w<k>` is id k + 2."""
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {"[UNK]": 0, "[EOS]": 1, **{f"w{k}": k + 2 for k in range(100)}}
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return t


def test_tokenize_writes_megatron_shards_with_documents(tmp_path: Path) -> None:
    import json

    rng = np.random.default_rng(0)
    docs = [rng.integers(0, 100, size=rng.integers(5, 60)) for _ in range(300)]
    src = tmp_path / "src"
    src.mkdir()
    for k in range(3):
        with open(src / f"{k}.jsonl", "w") as f:
            for d in docs[k * 100:(k + 1) * 100]:
                f.write(json.dumps({"text": " ".join(f"w{x}" for x in d)}) + "\n")
    ix = forebay.index.tokenize(str(tmp_path / "tok"), str(src / "*.jsonl"), _words(), eos=1, shard_mb=0)
    stream = np.concatenate([np.append(d + 2, 1) for d in docs]).astype(np.int32)
    assert sorted(p.name for p in (tmp_path / "tok").glob("*.idx"))  # (Megatron shards)
    plan = forebay.Plan(ix.dataset, global_batch_size=4, seed=0, shuffle=forebay.Shuffle.NONE)
    pipe = forebay.Pipeline(plan).tokens(seq_len=50, documents=forebay.Documents(cu_seqlens=True)).to_numpy()
    ends = set(np.cumsum([len(d) + 1 for d in docs]).tolist())
    for step, b in pipe.steps():
        for slot, w in enumerate(b["window"]):
            t0 = int(w) * 50
            np.testing.assert_array_equal(np.asarray(b["tokens"])[slot], stream[t0:t0 + 51])
            assert _starts(np.asarray(b["cu_seqlens"]), slot, 50) == _boundaries(stream, ends, int(w), 50)
        if step == 20:
            break


def test_tokenize_prompts_mask_the_loss(tmp_path: Path) -> None:
    import json

    rows = [{"q": "w1 w2 w3", "a": "w4 w5"}, {"q": "w6", "a": "w7 w8 w9 w10"}] * 40
    with open(tmp_path / "sft.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    ix = forebay.index.tokenize(str(tmp_path / "tok"), str(tmp_path / "sft.jsonl"), _words(), column="a",
                                prompt="q", eos=1)
    # Per document: prompt ids (masked), response ids and eos (counted).
    mask = np.concatenate([[0] * len(r["q"].split()) + [1] * (len(r["a"].split()) + 1) for r in rows])
    plan = forebay.Plan(ix.dataset, global_batch_size=2, seed=1)
    pipe = forebay.Pipeline(plan).tokens(seq_len=16, loss_mask=True).to_numpy()
    for step, b in pipe.steps():
        lm = np.asarray(b["loss_mask"])
        assert lm.shape == (2, 16) and lm.dtype == np.float32
        for slot, w in enumerate(b["window"]):
            t0 = int(w) * 16
            np.testing.assert_array_equal(lm[slot], mask[t0 + 1:t0 + 17])  # (the targets' mask)
        if step == 10:
            break
    with pytest.raises(ValueError, match="loss_mask and fim"):
        forebay.Pipeline(plan).tokens(16, loss_mask=True, fim=forebay.FIM(0.5, 2, 3, 4))


@pytest.mark.parametrize("shuffle", [forebay.Blocks(16, 4), forebay.Shuffle.GLOBAL, forebay.Shuffle.NONE])
@pytest.mark.parametrize("batch", [4, 64])
def test_document_packing_packs_whole_documents(tmp_path: Path, shuffle: Any, batch: int) -> None:
    rng = np.random.default_rng(5)
    lens = rng.integers(10, 120, size=400).tolist() + [500]  # (one longer than a sample: cut to it)
    ids = (100 + np.arange(sum(lens)) % 60000).astype(np.uint16)
    half = sum(lens[:200])
    _megatron(tmp_path / "a", ids[:half], lens[:200])
    _megatron(tmp_path / "b", ids[half:], lens[200:])
    starts = np.concatenate([[0], np.cumsum(lens)])
    first_ids = {int(ids[a]): k for k, a in enumerate(starts[:-1])}
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "*.bin"))
    plan = forebay.Plan(ix.dataset, global_batch_size=batch, seed=1, shuffle=shuffle)
    pipe = forebay.Pipeline(plan).tokens(
        seq_len=255, packing=forebay.DocumentPacking(pad_id=7), loss_mask=True,
        documents=forebay.Documents(cu_seqlens=True)).to_numpy()
    seen: set[int] = set()
    for step, b in pipe.epoch(0):
        t, cu, lm = np.asarray(b["tokens"]), np.asarray(b["cu_seqlens"]), np.asarray(b["loss_mask"])
        for slot in range(len(t)):
            if b["source_epoch"][slot] != 0:  # (the epoch's last step carries on into the next)
                continue
            row, at, segs = t[slot], 0, _starts(cu, slot, 255)
            k = 0
            while at < 256 and row[at] != 7:
                d = first_ids[int(row[at])]  # (each segment starts a document)
                n = min(lens[d], 256 - at)
                np.testing.assert_array_equal(row[at:at + n], ids[starts[d]:starts[d] + n])
                assert segs[k] == at and lm[slot, at:at + n - 1].all() and (at + n > 255 or lm[slot, at + n - 1] == 0)
                assert d not in seen
                seen.add(d)
                at, k = at + n, k + 1
            assert (row[at:] == 7).all() and not lm[slot, at:].any()
    assert len(seen) == len(lens)  # (every document once in the epoch)


def test_packing_needs_a_document_index(tmp_path: Path) -> None:
    np.save(tmp_path / "x.npy", _stream(2000, 0).astype(np.uint16))
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "x.npy"))
    pipe = forebay.Pipeline(forebay.Plan(ix.dataset, global_batch_size=2)).tokens(
        16, packing=forebay.DocumentPacking()).to_numpy()
    with pytest.raises(ValueError, match="document index"):
        next(iter(pipe))


def test_int32_ids_on_request(tmp_path: Path) -> None:
    ids = _stream(5000, 3).astype(np.uint16)
    np.save(tmp_path / "x.npy", ids)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "x.npy"))
    plan = forebay.Plan(ix.dataset, global_batch_size=4, seed=0, shuffle=forebay.Shuffle.NONE)
    _, b = next(iter(forebay.Pipeline(plan).tokens(16, dtype=forebay.DType.INT32).to_numpy()))
    t = np.asarray(b["tokens"])
    assert t.dtype == np.int32
    np.testing.assert_array_equal(t, np.stack([ids[i * 16:i * 16 + 17] for i in range(4)]))
    with pytest.raises(ValueError, match="INT64 or"):
        forebay.Pipeline(plan).tokens(16, dtype=forebay.DType.FLOAT32)


def test_loss_mask_without_files_masks_targets_after_eos(tmp_path: Path) -> None:
    ids = _stream(6000, 11).astype(np.uint16)
    ids[::37] = 0  # end-of-document ids
    np.save(tmp_path / "x.npy", ids)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "x.npy"))
    plan = forebay.Plan(ix.dataset, global_batch_size=4, seed=2)
    for docs, eos_masked in ((None, False), (forebay.Documents(position_ids=True, eos=0), True)):
        pipe = forebay.Pipeline(plan).tokens(32, loss_mask=True, documents=docs).to_numpy()
        for step, b in pipe.steps():
            t, lm = np.asarray(b["tokens"]), np.asarray(b["loss_mask"])
            want = (t[:, :-1] != 0).astype(np.float32) if eos_masked else np.ones((4, 32), np.float32)
            np.testing.assert_array_equal(lm, want)
            if step == 20:
                break


def _shards(tmp_path: Path, parts: list[np.ndarray]) -> Any:
    for k, ids in enumerate(parts):
        np.save(tmp_path / f"{k:02d}.npy", ids.astype(np.uint32))
    return forebay.index.tokens(str(tmp_path), str(tmp_path / "*.npy"))


def test_rows_build_the_streams_from_the_named_rows_alone(tmp_path: Path) -> None:
    a, b, c = np.arange(10), 100 + np.arange(13), 200 + np.arange(20)
    ix = _shards(tmp_path, [a, b, c])
    for rows, stream in (([0, 2], np.concatenate([a, c])), ([1], b), ([0], a)):
        plan = forebay.Plan(ix.dataset, global_batch_size=2, rows=rows, shuffle=forebay.Shuffle.NONE)
        pipe = forebay.Pipeline(plan).tokens(seq_len=4, documents=forebay.Documents(cu_seqlens=True)).to_numpy()
        windows = (len(stream) - 1) // 4
        assert pipe.steps_per_epoch(0) == -(-windows // 2)
        for step, batch in pipe.epoch(0):
            t, cu = np.asarray(batch["tokens"]), np.asarray(batch["cu_seqlens"])
            for slot, w in enumerate(batch["window"]):
                # Each window is the selected rows' stream: the one crossing from row 0 to row 2 joins them, and
                # never holds a token of a row left out.
                np.testing.assert_array_equal(t[slot], stream[int(w) * 4:int(w) * 4 + 5])
                if rows == [0, 2] and int(w) == 2:  # (tokens 8..12: 8 9 | 200 201 202, a document boundary)
                    assert _starts(cu, slot, 4) == [0, 2]
            assert set(np.asarray(batch["row"]).tolist()) <= set(rows)


def test_partial_epochs_deliver_every_window_once(tmp_path: Path) -> None:
    ids = np.arange(21)  # 5 windows of 4
    ix = _shards(tmp_path, [ids])
    windows = {}
    for last in (forebay.Last.PARTIAL, forebay.Last.DROP, forebay.Last.WRAP):
        plan = forebay.Plan(ix.dataset, global_batch_size=2, shuffle=forebay.Shuffle.NONE, last=last)
        pipe = forebay.Pipeline(plan).tokens(4, loss_mask=True,
                                             documents=forebay.Documents(cu_seqlens=True, segment_ids=True)).to_numpy()
        got = []
        for e in (0, 1):
            for step, b in pipe.epoch(e):
                t = np.asarray(b["tokens"])
                n = len(t)
                assert np.asarray(b["loss_mask"]).shape == (n, 4) and np.asarray(b["segment_ids"]).shape == (n, 4)
                assert np.asarray(b["cu_seqlens"])[-1] == n * 4
                for slot, w in enumerate(b["window"]):
                    np.testing.assert_array_equal(t[slot], ids[int(w) * 4:int(w) * 4 + 5])
                got.append((e, list(np.asarray(b["epoch"])), [int(w) for w in b["window"]]))
        windows[last] = got
    assert windows[forebay.Last.PARTIAL] == [(0, [0, 0], [0, 1]), (0, [0, 0], [2, 3]), (0, [0], [4]),
                                             (1, [1, 1], [0, 1]), (1, [1, 1], [2, 3]), (1, [1], [4])]
    assert windows[forebay.Last.DROP] == [(0, [0, 0], [0, 1]), (0, [0, 0], [2, 3]),
                                          (1, [1, 1], [0, 1]), (1, [1, 1], [2, 3])]
    assert windows[forebay.Last.WRAP][2] == (0, [0, 1], [4, 0])  # (the step carries on into epoch 1)


def test_partial_epochs_on_several_ranks_count_each_target_once(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    ids = rng.integers(0, 50, size=41)  # 5 windows of 8
    ix = _shards(tmp_path, [ids])
    logp = rng.standard_normal(50)  # (a toy model: a fixed score per target id)
    want = sum(float(logp[ids[w * 8 + 1:w * 8 + 9]].sum()) for w in range(5))
    total, targets, sizes = 0.0, 0, []
    for rank in (0, 1):
        plan = forebay.Plan(ix.dataset, global_batch_size=4, world_size=2, rank=rank, shuffle=forebay.Shuffle.NONE,
                            last=forebay.Last.PARTIAL)
        pipe = forebay.Pipeline(plan).tokens(8).to_numpy()
        for step, b in pipe.epoch(0):
            t = np.asarray(b["tokens"])
            sizes.append((rank, step, len(t)))
            total += float(logp[t[:, 1:]].sum())
            targets += t[:, 1:].size
    assert sizes == [(0, 0, 2), (0, 1, 1), (1, 0, 2), (1, 1, 0)]  # (rank 1's last batch is empty)
    assert targets == 5 * 8 and total == pytest.approx(want)


def test_resume_needs_the_same_token_settings(tmp_path: Path) -> None:
    ix = _shards(tmp_path, [np.arange(400)])
    plan = forebay.Plan(ix.dataset, global_batch_size=2, seed=1)
    pipe = forebay.Pipeline(plan).tokens(4).to_numpy()
    for step, _ in pipe.steps():
        if step == 2:
            break
    state = pipe.state_dict()
    for other in (forebay.Pipeline(plan).tokens(2), forebay.Pipeline(plan).tokens(4, loss_mask=True),
                  forebay.Pipeline(plan).tokens(4, documents=forebay.Documents(cu_seqlens=True)),
                  forebay.Pipeline(plan).tokens(4, fim=forebay.FIM(0.5, 1, 2, 3))):
        with pytest.raises(ValueError, match="tokens"):
            other.to_numpy().load_state_dict(state)
    # The same settings resume, on another rank layout too (and with other id dtypes).
    two = dataclasses.replace(plan, world_size=2, rank=1)
    forebay.Pipeline(two).tokens(4, dtype=forebay.DType.INT32).to_numpy().load_state_dict(state)


def test_tokenize_refuses_values_that_are_not_text(tmp_path: Path) -> None:
    """A structured record (chat messages) or a number is an error, not its Python repr tokenized."""
    import json

    msgs = [{"role": "user", "content": "w1"}, {"role": "assistant", "content": "w2"}]
    for i, value in enumerate([msgs, 7, None]):
        path = tmp_path / f"r{i}.jsonl"
        path.write_text(json.dumps({"text": value}) + "\n")
        with pytest.raises(ValueError, match="'text' holds .*, not text"):
            forebay.index.tokenize(str(tmp_path / f"tok{i}"), str(path), _words())


def test_tokenize_again_into_the_same_directory_replaces_the_loss_mask(tmp_path: Path) -> None:
    import json

    rows = [{"q": "w1 w2 w3", "a": "w4 w5", "text": "w1 w2 w3 w4 w5"}] * 20
    with open(tmp_path / "src.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    forebay.index.tokenize(str(tmp_path / "tok"), str(tmp_path / "src.jsonl"), _words(), column="a", prompt="q", eos=1)
    again = forebay.index.tokenize(str(tmp_path / "tok"), str(tmp_path / "src.jsonl"), _words(), eos=1)
    fresh = forebay.index.tokenize(str(tmp_path / "fresh"), str(tmp_path / "src.jsonl"), _words(), eos=1)
    for ix in (again, fresh):
        plan = forebay.Plan(ix.dataset, global_batch_size=2, shuffle=forebay.Shuffle.NONE)
        _, b = next(iter(forebay.Pipeline(plan).tokens(8, loss_mask=True).to_numpy()))
        assert np.asarray(b["loss_mask"]).all()  # (pretraining text: every target counts)


def test_tokenize_widens_ids_for_a_large_eos(tmp_path: Path) -> None:
    import json

    with open(tmp_path / "src.jsonl", "w") as f:
        f.writelines(json.dumps({"text": "w1 w2 w3"}) + "\n" for _ in range(20))
    ix = forebay.index.tokenize(str(tmp_path / "tok"), str(tmp_path / "src.jsonl"), _words(), eos=70000)
    plan = forebay.Plan(ix.dataset, global_batch_size=2, shuffle=forebay.Shuffle.NONE)
    _, b = next(iter(forebay.Pipeline(plan).tokens(8).to_numpy()))
    np.testing.assert_array_equal(np.asarray(b["tokens"])[0], [3, 4, 5, 70000, 3, 4, 5, 70000, 3])
    from forebay import _forebay
    from forebay.text import _tokenizer_json

    with pytest.raises(ValueError, match="eos=70000"):
        _forebay.TokenShardWriter(_tokenizer_json(_words()), str(tmp_path / "narrow"), eos=70000, width=2)


def test_packed_chunks_stay_bounded_across_epochs_on_several_ranks(tmp_path: Path) -> None:
    from forebay import _forebay

    ids = (100 + np.arange(256 * 64) % 60000).astype(np.uint16)
    _megatron(tmp_path / "a", ids, [64] * 256)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "*.bin"))
    for size in (1, 2):
        plan = forebay.Plan(ix.dataset, global_batch_size=4, world_size=size, rank=0, shuffle=forebay.Blocks(4, 1))
        pipe = forebay.Pipeline(plan).tokens(63, packing=forebay.DocumentPacking()).to_numpy()
        args, kw = pipe._token_args()
        kw["device"] = None
        lane = _forebay.TokenLane(*args, **kw)
        try:
            held = []
            for _ in range(256 * 12 // 4):  # 12 epochs of 256 documents, one per sample
                lane.next()
                held.append(lane.held())
        finally:
            lane.close()
        # A pool is one chunk of 4 documents: the lane holds this pool's and the ones read ahead, never the epochs.
        assert max(c for c, _ in held) <= 8, (size, max(held))


def test_rows_with_a_mixture_keep_every_source(tmp_path: Path) -> None:
    for corpus, base in (("web", 0), ("code", 100_000)):
        (tmp_path / corpus).mkdir()
        for k in range(3):
            np.save(tmp_path / corpus / f"{k}.npy", (base + 10_000 * k + np.arange(3000)).astype(np.uint32))
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "**/*.npy"), path=forebay.index.Template("{corpus}/**"))
    mix = forebay.Mixture("corpus", proportion={"code": 0.5})
    # Rows 0 and 3: the first file of each corpus (rows in path order: code/0 .. code/2, web/0 .. web/2).
    plan = forebay.Plan(ix.dataset, global_batch_size=8, seed=0, weights=mix, rows=[0, 3])
    pipe = forebay.Pipeline(plan).tokens(seq_len=16).to_numpy()
    for step, b in pipe.steps():
        t = np.asarray(b["tokens"])
        assert ((t < 3000) | ((t >= 100_000) & (t < 103_000))).all()
        assert set(np.asarray(b["row"]).tolist()) <= {0, 3}
        if step == 30:
            break
    with pytest.raises(ValueError, match="selects no rows of corpus"):
        next(iter(forebay.Pipeline(dataclasses.replace(plan, rows=[3, 4, 5])).tokens(seq_len=16).to_numpy()))
