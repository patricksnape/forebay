"""Token pipelines: forebay.index.tokens over Megatron, NumPy, datatrove and raw files, and forebay.Tokens
under forebay.TokenWindows."""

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
    ptrs = np.concatenate([[0], np.cumsum(lens[:-1].astype(np.int64) * ids.itemsize)]).astype(
        np.int64
    )
    head = (
        b"MMIDIDX\x00\x00"
        + struct.pack("<Q", 1)
        + bytes([code])
        + struct.pack("<QQ", len(docs), len(docs) + 1)
    )
    doc_idx = np.arange(len(docs) + 1, dtype=np.int64)
    path.with_suffix(".idx").write_bytes(head + lens.tobytes() + ptrs.tobytes() + doc_idx.tobytes())


def _tokens(
    plan: forebay.Plan,
    seq_len: int,
    packing: forebay.DocumentPacking | None = None,
    document_order: forebay.DocumentOrder = forebay.DocumentOrder.STORAGE,
    **source: Any,
) -> forebay.Pipeline:
    """`plan` cut into windows of `seq_len` tokens (`TokenWindows`), read by `forebay.Tokens(**source)`."""
    units = forebay.TokenWindows(seq_len, packing=packing, order=document_order)
    return forebay.Pipeline(dataclasses.replace(plan, units=units), forebay.Tokens(**source))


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
    pipe = _tokens(plan, seq_len=64).to_numpy()
    windows = (5000 - 1) // 64
    assert pipe.plan.steps(0) == -(-windows // 8)
    seen = set()
    for step, b in pipe.epoch(0):
        t = np.asarray(b["tokens"])
        assert t.shape == (8, 65) and t.dtype == np.int64
        for row, w in zip(t, b["window"]):
            start = int(w) * 64
            np.testing.assert_array_equal(row, ids[start : start + 65].astype(np.int64))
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
            forebay.index.tokens(
                str(tmp_path),
                str(tmp_path / name),
                format=None if fmt == "datatrove" else forebay.index.TokenFormat.RAW,
            )
        ix = forebay.index.tokens(
            str(tmp_path),
            str(tmp_path / name),
            dtype=forebay.DType.UINT32,
            format=None if fmt == "datatrove" else forebay.index.TokenFormat.RAW,
        )
    plan = forebay.Plan(ix.dataset, global_batch_size=4, seed=0, shuffle=forebay.Shuffle.NONE)
    _, b = next(iter(_tokens(plan, seq_len=10).to_numpy()))
    np.testing.assert_array_equal(
        np.asarray(b["tokens"]), np.stack([ids[i * 10 : i * 10 + 11] for i in range(4)])
    )


def test_pieces_split_large_files_into_one_stream(tmp_path: Path) -> None:
    ids = _stream(1 << 19, 0).astype(np.int32)  # 2 MiB: two pieces of 1 MiB
    np.save(tmp_path / "big.npy", ids)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "big.npy"), piece_mb=1)
    assert ix.rows == 2
    plan = forebay.Plan(ix.dataset, global_batch_size=2, seed=0, shuffle=forebay.Shuffle.NONE)
    pipe = _tokens(plan, seq_len=1000).to_numpy()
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
    ix = forebay.index.tokens(
        str(tmp_path),
        str(tmp_path / "**/*.npy"),
        fields_from_path=forebay.index.Template("{corpus}/**"),
    )
    plan = forebay.Plan(
        ix.dataset,
        global_batch_size=64,
        seed=1,
        weights=forebay.Mixture("corpus", proportion={"code": 0.25}),
        shuffle=forebay.Blocks(8, 4),
    )
    pipe = _tokens(plan, seq_len=32).to_numpy()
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
    pipe = _tokens(plan, seq_len=50).to_numpy()
    full = []
    for step, b in pipe.steps():
        full.append(np.asarray(b["tokens"]).copy())
        if step == 9:
            state = pipe.state_dict()
        if step == 19:
            break
    again = _tokens(plan, seq_len=50).to_numpy()
    again.load_state_dict(state)
    for step, b in again.steps():
        np.testing.assert_array_equal(np.asarray(b["tokens"]), full[step])
        if step == 19:
            break


def test_plan_settings_that_do_not_apply_raise(tmp_path: Path) -> None:
    np.save(tmp_path / "x.npy", _stream(2000, 0).astype(np.uint16))
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "x.npy"))
    with pytest.raises(ValueError, match="Runs"):
        _tokens(
            forebay.Plan(ix.dataset, global_batch_size=4, shuffle=forebay.Runs(2)), 8
        ).to_numpy()
    with pytest.raises(ValueError, match="Mixture"):
        _tokens(
            forebay.Plan(ix.dataset, global_batch_size=4, weights=forebay.Weight("first_token")), 8
        ).to_numpy()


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
    pipe = _tokens(plan, seq_len=128, documents=docs).to_numpy()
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
        pipe = _tokens(plan, seq_len=100, documents=docs).to_numpy()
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
        pipe = _tokens(plan, seq_len=256, fim=fim).to_numpy()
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
    p, s, m = (
        (t == x).sum(axis=1) for x in (10, 11 + 1, 11)
    )  # prefix, suffix, middle sentinels per window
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
            for d in docs[k * 100 : (k + 1) * 100]:
                f.write(json.dumps({"text": " ".join(f"w{x}" for x in d)}) + "\n")
    ix = forebay.index.tokenize(
        str(tmp_path / "tok"), str(src / "*.jsonl"), _words(), eos=1, shard_mb=0
    )
    stream = np.concatenate([np.append(d + 2, 1) for d in docs]).astype(np.int32)
    assert sorted(p.name for p in (tmp_path / "tok").glob("*.idx"))  # (Megatron shards)
    plan = forebay.Plan(ix.dataset, global_batch_size=4, seed=0, shuffle=forebay.Shuffle.NONE)
    pipe = _tokens(plan, seq_len=50, documents=forebay.Documents(cu_seqlens=True)).to_numpy()
    ends = set(np.cumsum([len(d) + 1 for d in docs]).tolist())
    for step, b in pipe.steps():
        for slot, w in enumerate(b["window"]):
            t0 = int(w) * 50
            np.testing.assert_array_equal(np.asarray(b["tokens"])[slot], stream[t0 : t0 + 51])
            assert _starts(np.asarray(b["cu_seqlens"]), slot, 50) == _boundaries(
                stream, ends, int(w), 50
            )
        if step == 20:
            break


def test_tokenize_prompts_mask_the_loss(tmp_path: Path) -> None:
    import json

    rows = [{"q": "w1 w2 w3", "a": "w4 w5"}, {"q": "w6", "a": "w7 w8 w9 w10"}] * 40
    with open(tmp_path / "sft.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    ix = forebay.index.tokenize(
        str(tmp_path / "tok"), str(tmp_path / "sft.jsonl"), _words(), column="a", prompt="q", eos=1
    )
    # Per document: prompt ids (masked), response ids and eos (counted).
    mask = np.concatenate(
        [[0] * len(r["q"].split()) + [1] * (len(r["a"].split()) + 1) for r in rows]
    )
    plan = forebay.Plan(ix.dataset, global_batch_size=2, seed=1)
    pipe = _tokens(plan, seq_len=16, loss_mask=True).to_numpy()
    for step, b in pipe.steps():
        lm = np.asarray(b["loss_mask"])
        assert lm.shape == (2, 16) and lm.dtype == np.float32
        for slot, w in enumerate(b["window"]):
            t0 = int(w) * 16
            np.testing.assert_array_equal(lm[slot], mask[t0 + 1 : t0 + 17])  # (the targets' mask)
        if step == 10:
            break
    with pytest.raises(ValueError, match="loss_mask and fim"):
        _tokens(plan, 16, loss_mask=True, fim=forebay.FIM(0.5, 2, 3, 4))


@pytest.mark.parametrize(
    "shuffle", [forebay.Blocks(16, 4), forebay.Shuffle.GLOBAL, forebay.Shuffle.NONE]
)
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
    pipe = _tokens(
        plan,
        seq_len=255,
        packing=forebay.DocumentPacking(pad_id=7),
        loss_mask=True,
        documents=forebay.Documents(cu_seqlens=True),
    ).to_numpy()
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
                np.testing.assert_array_equal(row[at : at + n], ids[starts[d] : starts[d] + n])
                assert (
                    segs[k] == at
                    and lm[slot, at : at + n - 1].all()
                    and (at + n > 255 or lm[slot, at + n - 1] == 0)
                )
                assert d not in seen
                seen.add(d)
                at, k = at + n, k + 1
            assert (row[at:] == 7).all() and not lm[slot, at:].any()
    assert len(seen) == len(lens)  # (every document once in the epoch)


def test_packing_needs_a_document_index(tmp_path: Path) -> None:
    np.save(tmp_path / "x.npy", _stream(2000, 0).astype(np.uint16))
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "x.npy"))
    pipe = _tokens(
        forebay.Plan(ix.dataset, global_batch_size=2), 16, packing=forebay.DocumentPacking()
    ).to_numpy()
    with pytest.raises(ValueError, match="document index"):
        next(iter(pipe))


def test_int32_ids_on_request(tmp_path: Path) -> None:
    ids = _stream(5000, 3).astype(np.uint16)
    np.save(tmp_path / "x.npy", ids)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "x.npy"))
    plan = forebay.Plan(ix.dataset, global_batch_size=4, seed=0, shuffle=forebay.Shuffle.NONE)
    _, b = next(iter(_tokens(plan, 16, dtype=forebay.DType.INT32).to_numpy()))
    t = np.asarray(b["tokens"])
    assert t.dtype == np.int32
    np.testing.assert_array_equal(t, np.stack([ids[i * 16 : i * 16 + 17] for i in range(4)]))
    with pytest.raises(ValueError, match="INT64 or"):
        _tokens(plan, 16, dtype=forebay.DType.FLOAT32)


def test_loss_mask_without_files_masks_targets_after_eos(tmp_path: Path) -> None:
    ids = _stream(6000, 11).astype(np.uint16)
    ids[::37] = 0  # end-of-document ids
    np.save(tmp_path / "x.npy", ids)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "x.npy"))
    plan = forebay.Plan(ix.dataset, global_batch_size=4, seed=2)
    for docs, eos_masked in ((None, False), (forebay.Documents(position_ids=True, eos=0), True)):
        pipe = _tokens(plan, 32, loss_mask=True, documents=docs).to_numpy()
        for step, b in pipe.steps():
            t, lm = np.asarray(b["tokens"]), np.asarray(b["loss_mask"])
            want = (
                (t[:, :-1] != 0).astype(np.float32) if eos_masked else np.ones((4, 32), np.float32)
            )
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
        plan = forebay.Plan(
            ix.dataset, global_batch_size=2, rows=rows, shuffle=forebay.Shuffle.NONE
        )
        pipe = _tokens(plan, seq_len=4, documents=forebay.Documents(cu_seqlens=True)).to_numpy()
        windows = (len(stream) - 1) // 4
        assert pipe.plan.steps(0) == -(-windows // 2)
        for step, batch in pipe.epoch(0):
            t, cu = np.asarray(batch["tokens"]), np.asarray(batch["cu_seqlens"])
            for slot, w in enumerate(batch["window"]):
                # Each window is the selected rows' stream: the one crossing from row 0 to row 2 joins them, and
                # never holds a token of a row left out.
                np.testing.assert_array_equal(t[slot], stream[int(w) * 4 : int(w) * 4 + 5])
                if (
                    rows == [0, 2] and int(w) == 2
                ):  # (tokens 8..12: 8 9 | 200 201 202, a document boundary)
                    assert _starts(cu, slot, 4) == [0, 2]
            assert set(np.asarray(batch["row"]).tolist()) <= set(rows)


def test_partial_epochs_deliver_every_window_once(tmp_path: Path) -> None:
    ids = np.arange(21)  # 5 windows of 4
    ix = _shards(tmp_path, [ids])
    windows = {}
    for last in (forebay.Last.PARTIAL, forebay.Last.DROP, forebay.Last.WRAP):
        plan = forebay.Plan(
            ix.dataset, global_batch_size=2, shuffle=forebay.Shuffle.NONE, last=last
        )
        pipe = _tokens(
            plan, 4, loss_mask=True, documents=forebay.Documents(cu_seqlens=True, segment_ids=True)
        ).to_numpy()
        got = []
        for e in (0, 1):
            for step, b in pipe.epoch(e):
                t = np.asarray(b["tokens"])
                n = len(t)
                assert np.asarray(b["loss_mask"]).shape == (n, 4) and np.asarray(
                    b["segment_ids"]
                ).shape == (n, 4)
                assert np.asarray(b["cu_seqlens"])[-1] == n * 4
                for slot, w in enumerate(b["window"]):
                    np.testing.assert_array_equal(t[slot], ids[int(w) * 4 : int(w) * 4 + 5])
                got.append((e, list(np.asarray(b["epoch"])), [int(w) for w in b["window"]]))
        windows[last] = got
    assert windows[forebay.Last.PARTIAL] == [
        (0, [0, 0], [0, 1]),
        (0, [0, 0], [2, 3]),
        (0, [0], [4]),
        (1, [1, 1], [0, 1]),
        (1, [1, 1], [2, 3]),
        (1, [1], [4]),
    ]
    assert windows[forebay.Last.DROP] == [
        (0, [0, 0], [0, 1]),
        (0, [0, 0], [2, 3]),
        (1, [1, 1], [0, 1]),
        (1, [1, 1], [2, 3]),
    ]
    assert windows[forebay.Last.WRAP][2] == (
        0,
        [0, 1],
        [4, 0],
    )  # (the step carries on into epoch 1)


def test_partial_epochs_on_several_ranks_count_each_target_once(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    ids = rng.integers(0, 50, size=41)  # 5 windows of 8
    ix = _shards(tmp_path, [ids])
    logp = rng.standard_normal(50)  # (a toy model: a fixed score per target id)
    want = sum(float(logp[ids[w * 8 + 1 : w * 8 + 9]].sum()) for w in range(5))
    total, targets, sizes = 0.0, 0, []
    for rank in (0, 1):
        plan = forebay.Plan(
            ix.dataset,
            global_batch_size=4,
            world_size=2,
            rank=rank,
            shuffle=forebay.Shuffle.NONE,
            last=forebay.Last.PARTIAL,
        )
        pipe = _tokens(plan, 8).to_numpy()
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
    pipe = _tokens(plan, 4).to_numpy()
    for step, _ in pipe.steps():
        if step == 2:
            break
    state = pipe.state_dict()
    for other in (
        _tokens(plan, 2),
        _tokens(plan, 4, loss_mask=True),
        _tokens(plan, 4, documents=forebay.Documents(cu_seqlens=True)),
        _tokens(plan, 4, fim=forebay.FIM(0.5, 1, 2, 3)),
    ):
        with pytest.raises(ValueError, match="tokens"):
            other.to_numpy().load_state_dict(state)
    # The same settings resume, on another rank layout too (and with other id dtypes).
    two = dataclasses.replace(plan, world_size=2, rank=1)
    _tokens(two, 4, dtype=forebay.DType.INT32).to_numpy().load_state_dict(state)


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
    forebay.index.tokenize(
        str(tmp_path / "tok"), str(tmp_path / "src.jsonl"), _words(), column="a", prompt="q", eos=1
    )
    again = forebay.index.tokenize(
        str(tmp_path / "tok"), str(tmp_path / "src.jsonl"), _words(), eos=1
    )
    fresh = forebay.index.tokenize(
        str(tmp_path / "fresh"), str(tmp_path / "src.jsonl"), _words(), eos=1
    )
    for ix in (again, fresh):
        plan = forebay.Plan(ix.dataset, global_batch_size=2, shuffle=forebay.Shuffle.NONE)
        _, b = next(iter(_tokens(plan, 8, loss_mask=True).to_numpy()))
        assert np.asarray(b["loss_mask"]).all()  # (pretraining text: every target counts)


def test_tokenize_widens_ids_for_a_large_eos(tmp_path: Path) -> None:
    import json

    with open(tmp_path / "src.jsonl", "w") as f:
        f.writelines(json.dumps({"text": "w1 w2 w3"}) + "\n" for _ in range(20))
    ix = forebay.index.tokenize(
        str(tmp_path / "tok"), str(tmp_path / "src.jsonl"), _words(), eos=70000
    )
    plan = forebay.Plan(ix.dataset, global_batch_size=2, shuffle=forebay.Shuffle.NONE)
    _, b = next(iter(_tokens(plan, 8).to_numpy()))
    np.testing.assert_array_equal(np.asarray(b["tokens"])[0], [3, 4, 5, 70000, 3, 4, 5, 70000, 3])
    from forebay import _forebay
    from forebay.text import _tokenizer_json

    with pytest.raises(ValueError, match="eos=70000"):
        _forebay.TokenShardWriter(
            _tokenizer_json(_words()), str(tmp_path / "narrow"), eos=70000, width=2
        )


def test_packed_chunks_stay_bounded_across_epochs_on_several_ranks(tmp_path: Path) -> None:
    from forebay import _forebay

    ids = (100 + np.arange(256 * 64) % 60000).astype(np.uint16)
    _megatron(tmp_path / "a", ids, [64] * 256)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "*.bin"))
    for size in (1, 2):
        plan = forebay.Plan(
            ix.dataset, global_batch_size=4, world_size=size, rank=0, shuffle=forebay.Blocks(4, 1)
        )
        pipe = _tokens(plan, 63, packing=forebay.DocumentPacking()).to_numpy()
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
            np.save(
                tmp_path / corpus / f"{k}.npy",
                (base + 10_000 * k + np.arange(3000)).astype(np.uint32),
            )
    ix = forebay.index.tokens(
        str(tmp_path),
        str(tmp_path / "**/*.npy"),
        fields_from_path=forebay.index.Template("{corpus}/**"),
    )
    mix = forebay.Mixture("corpus", proportion={"code": 0.5})
    # Rows 0 and 3: the first file of each corpus (rows in path order: code/0 .. code/2, web/0 .. web/2).
    plan = forebay.Plan(ix.dataset, global_batch_size=8, seed=0, weights=mix, rows=[0, 3])
    pipe = _tokens(plan, seq_len=16).to_numpy()
    for step, b in pipe.steps():
        t = np.asarray(b["tokens"])
        assert ((t < 3000) | ((t >= 100_000) & (t < 103_000))).all()
        assert set(np.asarray(b["row"]).tolist()) <= {0, 3}
        if step == 30:
            break
    with pytest.raises(ValueError, match="selects no rows of corpus"):
        next(iter(_tokens(dataclasses.replace(plan, rows=[3, 4, 5]), seq_len=16).to_numpy()))


def _documents(
    tmp_path: Path, name: str, n_docs: int, seed: int, base: int = 0, mask: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two Megatron files under tmp_path/name of `n_docs` documents of 10 to 120 ids (ids base, base + 1, ...),
    with a loss mask beside each when `mask` (every other id of a file counts). Returns the stream, the documents'
    starts and the stream's loss mask (all ones without one)."""
    rng = np.random.default_rng(seed)
    lens = rng.integers(10, 120, size=n_docs)
    ids = (base + np.arange(int(lens.sum()))).astype(np.uint16)
    (tmp_path / name).mkdir(parents=True)
    half = n_docs // 2
    cut = int(lens[:half].sum())
    masks = []
    for k, (part, docs) in enumerate(((ids[:cut], lens[:half]), (ids[cut:], lens[half:]))):
        _megatron(tmp_path / name / f"{k}", part, docs.tolist())
        m = (np.arange(len(part)) % 2 if mask else np.ones(len(part))).astype(np.uint8)
        if mask:
            (tmp_path / name / f"{k}.loss").write_bytes(m.tobytes())
        masks.append(m)
    return ids, np.concatenate([[0], np.cumsum(lens)[:-1]]) + base, np.concatenate(masks)


@pytest.mark.parametrize(
    "shuffle", [forebay.Shuffle.GLOBAL, forebay.Blocks(4, 2), forebay.Shuffle.NONE]
)
def test_shuffled_documents_cut_windows_from_whole_documents(tmp_path: Path, shuffle: Any) -> None:
    ids, starts, _ = _documents(tmp_path, "c", 120, seed=1)
    ix = forebay.index.tokens(str(tmp_path / "c"), str(tmp_path / "c" / "*.bin"))
    seq, windows = 32, (len(ids) - 1) // 32
    plan = forebay.Plan(
        ix.dataset, global_batch_size=8, seed=4, shuffle=shuffle, last=forebay.Last.PARTIAL
    )

    def pipe() -> forebay.Pipeline:
        return _tokens(
            plan,
            seq,
            documents=forebay.Documents(cu_seqlens=True),
            document_order=forebay.DocumentOrder.SHUFFLED,
        ).to_numpy()

    first = set(starts.tolist())
    ends = set((np.append(starts[1:], len(ids))).tolist())  # (one past each document's last id)
    p = pipe()
    streams = []
    for e in range(3):
        stream = np.full(windows * seq + 1, -1, np.int64)
        for step, b in p.epoch(e):
            t, cu = np.asarray(b["tokens"]), np.asarray(b["cu_seqlens"])
            for slot, w in enumerate(np.asarray(b["window"])):
                stream[int(w) * seq : int(w) * seq + seq + 1] = t[slot]
                # Every document start inside the inputs starts a segment.
                assert _starts(cu, slot, seq) == [0] + [
                    i for i in range(1, seq) if int(t[slot, i]) in first
                ]
        # Every token of the epoch's stream once, and each document whole and in order: a step from one id to
        # the next is within a document, or from one document's end to another's start.
        assert (stream >= 0).all() and len(np.unique(stream)) == len(stream), f"epoch {e}"
        for x, y in zip(stream[:-1], stream[1:]):
            assert y == x + 1 and int(y) not in first or (int(x) + 1 in ends and int(y) in first)
        streams.append(stream)
    assert not np.array_equal(streams[0], streams[1]) and not np.array_equal(streams[1], streams[2])
    if shuffle is forebay.Shuffle.NONE:  # (the windows in order: the documents are what moved)
        assert not np.array_equal(streams[0], ids[: len(streams[0])])
    # A sample made on its own, and a resumed run, are what training gets.
    full, at = [], {}
    first = pipe()
    for step, b in first.steps():
        full.append(np.asarray(b["tokens"]).copy())
        at.update((int(p), (step, slot)) for slot, p in enumerate(np.asarray(b["position"])))
        if step == 4:
            state = first.state_dict()
        if step == 2 * windows // 8:
            break
    q = pipe()
    for position in sorted(at)[::37]:
        step, slot = at[position]
        np.testing.assert_array_equal(np.asarray(q.item_at(position)["tokens"]), full[step][slot])
    again = pipe()
    again.load_state_dict(state)
    for step, b in again.steps():
        assert step >= 5
        np.testing.assert_array_equal(np.asarray(b["tokens"]), full[step])
        if step == len(full) - 1:
            break


def test_shuffled_documents_with_a_mixture_rows_and_ranks(tmp_path: Path) -> None:
    _documents(tmp_path, "web", 80, seed=2)
    _documents(tmp_path, "code", 40, seed=3, base=30_000)
    ix = forebay.index.tokens(
        str(tmp_path),
        str(tmp_path / "**/*.bin"),
        fields_from_path=forebay.index.Template("{corpus}/**"),
    )
    rows = [r for r in range(4) if r != 1]  # (a file of one source left out)
    mix = forebay.Mixture("corpus", proportion={"code": 0.25})

    def batches(world: int, rank: int, last: forebay.Last) -> list[np.ndarray]:
        plan = forebay.Plan(
            ix.dataset,
            global_batch_size=8,
            seed=7,
            weights=mix,
            rows=rows,
            world_size=world,
            rank=rank,
            last=last,
            shuffle=forebay.Blocks(4, 2),
        )
        pipe = _tokens(plan, 16, document_order=forebay.DocumentOrder.SHUFFLED).to_numpy()
        out = []
        for step, b in pipe.steps():
            assert set(np.asarray(b["row"]).tolist()) <= set(rows)
            out.append(np.asarray(b["tokens"]).copy())
            if step == 40:
                return out
        return out

    for last in (forebay.Last.WRAP, forebay.Last.DROP):
        one = batches(1, 0, last)
        two = [np.concatenate(pair) for pair in zip(batches(2, 0, last), batches(2, 1, last))]
        for a, b in zip(one, two):
            np.testing.assert_array_equal(a, b)


def test_document_order_rules(tmp_path: Path) -> None:
    _documents(tmp_path, "c", 20, seed=0)
    ix = forebay.index.tokens(str(tmp_path / "c"), str(tmp_path / "c" / "*.bin"))
    plan = forebay.Plan(ix.dataset, global_batch_size=2, seed=1)
    with pytest.raises(ValueError, match="packing"):
        _tokens(
            plan,
            16,
            packing=forebay.DocumentPacking(0),
            document_order=forebay.DocumentOrder.SHUFFLED,
        )
    pipe = _tokens(plan, 16, document_order=forebay.DocumentOrder.SHUFFLED).to_numpy()
    for step, _ in pipe.steps():
        if step == 2:
            break
    with pytest.raises(
        ValueError, match="tokens"
    ):  # (another document order is another sequence of samples)
        _tokens(plan, 16).to_numpy().load_state_dict(pipe.state_dict())


def _sft_mixture(tmp_path: Path) -> tuple[Any, dict[str, np.ndarray]]:
    """Two sources: web, with loss masks (every other id counts), and chat, without (every id counts)."""
    _, _, web = _documents(tmp_path, "web", 60, seed=5, mask=True)
    _, _, chat = _documents(tmp_path, "chat", 30, seed=6, base=30_000)
    ix = forebay.index.tokens(
        str(tmp_path),
        str(tmp_path / "**/*.bin"),
        fields_from_path=forebay.index.Template("{corpus}/**"),
    )
    return ix, {"web": web, "chat": chat}


@pytest.mark.parametrize("last", [forebay.Last.WRAP, forebay.Last.PARTIAL])
def test_token_budget_previews_each_source(tmp_path: Path, last: forebay.Last) -> None:
    ix, masks = _sft_mixture(tmp_path)
    plan = forebay.Plan(
        ix.dataset,
        global_batch_size=8,
        seed=2,
        last=last,
        weights=forebay.Mixture("corpus", proportion={"chat": 0.5}),
    )
    pipe = _tokens(plan, 16, loss_mask=True).to_numpy()
    budget = pipe.token_budget(100_000)
    assert budget.steps == -(-100_000 // (8 * 16))
    names = forebay.attributes(ix.dataset).names["corpus"]
    assert [s.name for s in budget.sources] == sorted(names)
    # Each source's samples are those the steps deliver.
    delivered = np.zeros(2, np.int64)
    supervised = np.zeros(2)
    for step, b in pipe.steps():
        src = np.asarray(b["source"])
        delivered += np.bincount(src, minlength=2)
        supervised += np.bincount(src, weights=np.asarray(b["loss_mask"]).sum(1), minlength=2)
        if step == budget.steps - 1:
            break
    assert [s.samples for s in budget.sources] == delivered.tolist()
    assert budget.tokens == delivered.sum() * 16
    windows = {}
    for s in budget.sources:
        n = len(masks[s.name])
        windows[s.name] = (n - 1) // 16
        assert s.passes == pytest.approx(s.samples / windows[s.name])
        per_pass = int(masks[s.name][1 : windows[s.name] * 16 + 1].sum())
        assert s.supervised == round(s.passes * per_pass)
    # The chat source is half the samples, and every target of it counts: far more supervised tokens than web's.
    chat, web = (budget.sources[names.index(k)] for k in ("chat", "web"))
    assert chat.share == pytest.approx(0.5, abs=0.01)
    assert chat.supervised_share == pytest.approx(1.0) and web.supervised_share == pytest.approx(
        0.5, abs=0.02
    )
    # Over whole passes the preview's supervised count is what the batches carry (up to the last partial pass).
    for i, s in enumerate(budget.sources):
        assert supervised[i] == pytest.approx(s.supervised, rel=0.05)
    assert "chat" in budget.text() and "passes" in budget.text()
    with pytest.raises(ValueError, match="positive"):
        pipe.token_budget(0)


def test_explain_counts_supervised_targets(tmp_path: Path) -> None:
    ix, _ = _sft_mixture(tmp_path)
    plan = forebay.Plan(
        ix.dataset,
        global_batch_size=8,
        seed=2,
        weights=forebay.Mixture("corpus", proportion={"chat": 0.5}),
    )
    pipe = _tokens(plan, 16, loss_mask=True).to_numpy()
    names = forebay.attributes(ix.dataset).names["corpus"]
    counted, slots = np.zeros(2), np.zeros(2)
    for step, b in pipe.steps():
        src = np.asarray(b["source"])
        counted += np.bincount(src, weights=np.asarray(b["loss_mask"]).sum(1), minlength=2)
        slots += np.bincount(src, minlength=2) * 16
        if step == 29:
            break
    report = pipe.explain(print_report=False)
    lines = report.summary
    total = next(x for x in lines if x.startswith("supervised:"))
    assert total.startswith(f"supervised: {counted.sum():.0f} of {slots.sum():.0f} target slots")
    for i, name in enumerate(sorted(names)):
        line = next(x for x in lines if x.strip().startswith(f"{name}:"))
        assert f"{counted[i]:.0f} supervised" in line and f"of its {slots[i]:.0f} slots" in line
    # Without a loss mask there is nothing to count.
    plain = _tokens(plan, 16).to_numpy()
    for step, _ in plain.steps():
        if step == 5:
            break
    assert not any(x.startswith("supervised:") for x in plain.explain(print_report=False).summary)


def _packed(
    tmp_path: Path, lens: list[int], seq: int, batch: int, shuffle: Any, loss_mask: bool
) -> Any:
    ids = (100 + np.arange(sum(lens))).astype(np.uint16)
    _megatron(tmp_path / "a", ids, lens)
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "*.bin"))
    plan = forebay.Plan(ix.dataset, global_batch_size=batch, seed=2, shuffle=shuffle)
    return _tokens(
        plan,
        seq,
        packing=forebay.DocumentPacking(pad_id=7),
        loss_mask=loss_mask,
        documents=forebay.Documents(cu_seqlens=True, segment_ids=True, position_ids=True),
    ).to_numpy()


def test_item_at_rebases_a_packed_samples_offsets(tmp_path: Path) -> None:
    """Two seven-input samples of two four-id documents each: offsets [0, 4, 7, 11, 14]; the second's are [0, 4, 7]."""
    pipe = _packed(tmp_path, [4] * 8, 7, 2, forebay.Shuffle.NONE, False)
    _, b = next(iter(pipe))
    assert np.asarray(b["cu_seqlens"]).tolist() == [0, 4, 7, 11, 14] and b["max_seqlen"] == 4
    item = pipe.item_at(int(b["position"][1]))
    assert np.asarray(item["cu_seqlens"]).tolist() == [0, 4, 7] and item["max_seqlen"] == 4
    assert np.asarray(item["segment_ids"]).tolist() == [0, 0, 0, 0, 1, 1, 1]
    assert np.asarray(item["position_ids"]).tolist() == [0, 1, 2, 3, 0, 1, 2]


@pytest.mark.parametrize("shuffle", [forebay.Shuffle.GLOBAL, forebay.Blocks(16, 4)])
@pytest.mark.parametrize("loss_mask", [False, True])
def test_item_at_is_the_delivered_samples_slice(
    tmp_path: Path, shuffle: Any, loss_mask: bool
) -> None:
    """Every sample of a few packed batches: item_at's tokens, mask, positions and boundaries are its batch's."""
    seq = 31
    lens = np.random.default_rng(4).integers(3, 40, size=150).tolist()
    pipe = _packed(tmp_path, lens, seq, 4, shuffle, loss_mask)
    per_sample = ["tokens", "segment_ids", "position_ids", *(["loss_mask"] if loss_mask else [])]
    for step, b in pipe.steps():
        cu = np.asarray(b["cu_seqlens"])
        for slot, position in enumerate(np.asarray(b["position"]).tolist()):
            item = pipe.item_at(position)
            assert item["step"] == step and item["position"] == position
            for k in per_sample:
                np.testing.assert_array_equal(
                    np.asarray(item[k]), np.asarray(b[k])[slot], err_msg=k
                )
            want = cu[(cu >= slot * seq) & (cu <= (slot + 1) * seq)] - slot * seq
            got = np.asarray(item["cu_seqlens"])
            np.testing.assert_array_equal(got, want)
            assert got.dtype == np.int32 and item["max_seqlen"] == int(np.diff(want).max())
            # (the boundaries are where the segment ids change, and positions restart there)
            seg = np.asarray(item["segment_ids"])
            assert got.tolist() == [0, *(np.flatnonzero(np.diff(seg)) + 1).tolist(), seq]
            assert (np.asarray(item["position_ids"])[got[:-1]] == 0).all()
        if step == 3:
            break


def _delivered(pipe: Any, steps: int, sources: int) -> np.ndarray:
    """Each source's samples in the run's first `steps` steps, from the batches themselves."""
    out = np.zeros(sources, np.int64)
    for step, b in pipe.steps():
        if step == steps:
            break
        out += np.bincount(np.asarray(b["source"]), minlength=sources)
    return out


@pytest.mark.parametrize("last", [forebay.Last.WRAP, forebay.Last.DROP, forebay.Last.PARTIAL])
def test_a_token_budget_is_reached_by_the_fewest_steps_delivered(
    tmp_path: Path, last: forebay.Last
) -> None:
    """Five windows of 4, batches of 2: 24 tokens are six samples. WRAP and DROP deliver 2 a step (three steps);
    PARTIAL's epoch ends with one, so it takes a fourth step, into epoch 1: 7 samples, 28 tokens."""
    _megatron(tmp_path / "a", np.arange(21, dtype=np.uint16), [21])
    ix = forebay.index.tokens(str(tmp_path), str(tmp_path / "*.bin"))
    pipe = _tokens(forebay.Plan(ix.dataset, global_batch_size=2, seed=0, last=last), 4).to_numpy()
    want = {forebay.Last.WRAP: (3, 6), forebay.Last.DROP: (3, 6), forebay.Last.PARTIAL: (4, 7)}[
        last
    ]
    for asked in (1, 8, 9, 20, 24, 40, 41, 100):
        budget = pipe.token_budget(asked)
        delivered = _delivered(pipe, budget.steps, 1)
        assert (
            budget.sources[0].samples == int(delivered[0])
            and budget.tokens == int(delivered[0]) * 4
        )
        assert budget.tokens >= asked and budget.shortfall == 0
        fewer = _delivered(pipe, budget.steps - 1, 1)
        assert int(fewer[0]) * 4 < asked, (asked, budget.steps)  # (one step fewer falls short)
        if asked == 24:
            assert (budget.steps, budget.sources[0].samples) == want
    # One epoch of DROP or PARTIAL cannot hold 24 tokens (WRAP's fills its last batch from the next epoch): the
    # budget is all of its steps, and says what they lack.
    one = pipe.token_budget(24, epochs=1)
    assert one.tokens == int(_delivered(pipe, one.steps, 1)[0]) * 4
    if last is forebay.Last.WRAP:
        assert one == budget.__class__(24, 3, 1.0, one.sources) and one.shortfall == 0
    else:
        assert one.steps == pipe.plan.steps(0) and one.shortfall == 24 - one.tokens > 0
        assert "short by" in one.text()
    assert pipe.token_budget(8, epochs=1).shortfall == 0
    with pytest.raises(ValueError, match="epochs"):
        pipe.token_budget(8, epochs=0)


@pytest.mark.parametrize("last", [forebay.Last.WRAP, forebay.Last.DROP, forebay.Last.PARTIAL])
def test_a_mixtures_token_budget_matches_its_batches(tmp_path: Path, last: forebay.Last) -> None:
    ix, _ = _sft_mixture(tmp_path)
    plan = forebay.Plan(
        ix.dataset,
        global_batch_size=6,
        seed=2,
        last=last,
        weights=forebay.Mixture("corpus", proportion={"chat": 0.3}),
    )
    pipe = _tokens(plan, 16).to_numpy()
    for asked in (16, 5_000, 40_000):
        budget = pipe.token_budget(asked)
        delivered = _delivered(pipe, budget.steps, 2)
        assert [s.samples for s in budget.sources] == delivered.tolist()
        assert budget.tokens == delivered.sum() * 16 >= asked
        assert _delivered(pipe, budget.steps - 1, 2).sum() * 16 < asked
