"""Packed documents are planned once: the planner that previews and counts a packing plan and the lane that delivers
it read one token plan, so a corpus is packed once, and the preview, the delivered samples and a resume agree.

A training epoch's length is fixed by the source's first packing pass, and a training epoch can draw from the next
source epoch: `epoch` (training) and `source_epoch` are kept apart. `Pipeline._packed_view` is private until the
Plan owns its units."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

#: The documents' lengths (ids 0 to 19 in order), the sample length (seq_len + 1 tokens) and the padding id.
DOCS, SEQ, PAD = (6, 6, 4, 4), 9, 99


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A Megatron .bin / .idx pair of uint16 ids 0 to 19 in documents of 6, 6, 4 and 4 tokens, indexed."""
    d = tmp_path_factory.mktemp("packed")
    ids = np.arange(sum(DOCS), dtype=np.uint16)
    (d / "a.bin").write_bytes(ids.tobytes())
    lens = np.asarray(DOCS, np.int32)
    ptrs = np.concatenate([[0], np.cumsum(lens[:-1].astype(np.int64) * 2)]).astype(np.int64)
    head = (
        b"MMIDIDX\x00\x00"
        + struct.pack("<Q", 1)
        + bytes([8])
        + struct.pack("<QQ", len(DOCS), len(DOCS) + 1)
    )
    (d / "a.idx").write_bytes(
        head + lens.tobytes() + ptrs.tobytes() + np.arange(len(DOCS) + 1, dtype=np.int64).tobytes()
    )
    forebay.index.tokens(str(d / "ds"), str(d / "a.bin"))
    return str(d / "ds")


def _pipe(ds: str, seed: int) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(ds),
        global_batch_size=1,
        seed=seed,
        last=forebay.Last.PARTIAL,
        shuffle=forebay.Blocks(1, 2),
        units=forebay.TokenWindows(SEQ, packing=forebay.DocumentPacking(pad_id=PAD)),
    )
    return forebay.Pipeline(plan, forebay.Tokens(loss_mask=True)).to_numpy()


def _bounds() -> list[tuple[int, int]]:
    """Each document's tokens in the stream."""
    ends = np.cumsum(DOCS)
    return [(int(e - n), int(e)) for n, e in zip(DOCS, ends)]


def _expected_tokens(view: dict[str, Any], i: int) -> list[int]:
    """Sample `i`'s ids from its documents' spans alone: the documents in order, padded (cut at the sample)."""
    a, b = view["document_offsets"][i], view["document_offsets"][i + 1]
    ids = [
        t
        for f, e in zip(view["document_first"][a:b], view["document_end"][a:b])
        for t in range(f, e)
    ]
    return (ids + [PAD] * (SEQ + 1))[: SEQ + 1]


def _epoch(pipe: forebay.Pipeline, e: int) -> list[dict[str, Any]]:
    out = []
    for _, b in pipe.epoch(e):
        out.append({k: np.asarray(v).copy() for k, v in b.items() if isinstance(v, np.ndarray)})
    return out


@pytest.mark.parametrize(
    "seed, source_epochs", [(0, [[0, 0], [1, 1], [2, 2]]), (1, [[0, 0, 0], [1, 1, 2], [2, 3, 3]])]
)
def test_training_epochs_and_source_epochs(
    corpus: str, seed: int, source_epochs: list[list[int]]
) -> None:
    """Each training epoch holds the first packing pass's number of samples; with seed 1, training epoch 1 reaches
    into source epoch 2. The view names each sample's training epoch, source epoch and bin, and every source epoch
    packs each document exactly once into bins that fit."""
    pipe = _pipe(corpus, seed)
    n = len(source_epochs[0])
    view = pipe._packed_view(steps=3 * n, start=0)
    assert view["epoch"].tolist() == [e for e in range(3) for _ in range(n)]
    assert view["source_epoch"].reshape(3, n).tolist() == source_epochs
    assert view["real"].all() and view["source"].tolist() == [0] * 3 * n
    assert [(pipe._steps(e), pipe._samples(e)) for e in range(3)] == [
        (n, n)
    ] * 3  # (training epochs)
    spans = _bounds()
    seen: dict[int, list[int]] = {}
    for i in range(3 * n):
        a, b = view["document_offsets"][i], view["document_offsets"][i + 1]
        docs = view["documents"][a:b].tolist()
        assert [tuple(x) for x in zip(view["document_first"][a:b], view["document_end"][a:b])] == [
            spans[d] for d in docs
        ]
        assert sum(min(DOCS[d], SEQ + 1) for d in docs) <= SEQ + 1
        seen.setdefault(int(view["source_epoch"][i]), []).extend(docs)
    for e, docs in seen.items():
        if e < max(seen):  # (the last source epoch reached may be partly used)
            assert sorted(docs) == list(range(len(DOCS))), e


@pytest.mark.parametrize("seed", [0, 1])
def test_preview_delivery_and_resume_agree_on_one_packing(corpus: str, seed: int) -> None:
    """The lane reads the pipeline's token plan: its samples are the view's (ids rebuilt from the documents' spans,
    the training and source epochs and the bin), nothing is packed again to deliver them, and a pipeline resumed half
    way through an epoch delivers the rest."""
    pipe = _pipe(corpus, seed)
    shared = pipe._shared_token_plan()
    n = pipe.plan.steps(0)
    view = pipe._packed_view(steps=2 * n, start=0)
    it = pipe.steps()
    next(it)
    assert pipe._state["stats"]["lanes"][0].token_plan.same(
        shared
    )  # (the live lane reads the pipeline's plan)
    it.close()
    got = [b for e in range(2) for b in _epoch(pipe, e)]
    for i, b in enumerate(got):
        assert b["tokens"][0].tolist() == _expected_tokens(view, i)
        assert (
            int(b["epoch"][0]),
            int(b["source_epoch"][0]),
            int(b["window"][0]),
            int(b["position"][0]),
        ) == (
            int(view["epoch"][i]),
            int(view["source_epoch"][i]),
            int(view["bin"][i]),
            int(view["position"][i]),
        )
    # A resume onto a fresh pipeline, half way through epoch 1.
    a, b = pipe.plan.epoch_bounds(1)
    half = a + (b - a) // 2
    it = pipe.epoch(1)
    for _, batch in it:
        if int(batch["position"][0]) + 1 == half:
            state = pipe.state_dict()
            break
    it.close()
    again = _pipe(corpus, seed)
    again.load_state_dict(state)
    rest = _epoch(again, 1)
    assert [r["tokens"][0].tolist() for r in rest] == [
        _expected_tokens(view, i) for i in range(half, b)
    ]


def test_each_source_epoch_is_packed_once(tmp_path: Path) -> None:
    """Over a corpus whose epochs outlast the lane's read-ahead, previewing, counting and delivering two training
    epochs packs each source epoch it reaches once: none again, and resources() packs nothing."""
    rng = np.random.default_rng(0)
    docs = rng.integers(3, 9, 300).tolist()
    ids = np.arange(sum(docs), dtype=np.uint16)
    (tmp_path / "a.bin").write_bytes(ids.tobytes())
    lens = np.asarray(docs, np.int32)
    ptrs = np.concatenate([[0], np.cumsum(lens[:-1].astype(np.int64) * 2)]).astype(np.int64)
    head = (
        b"MMIDIDX\x00\x00"
        + struct.pack("<Q", 1)
        + bytes([8])
        + struct.pack("<QQ", len(docs), len(docs) + 1)
    )
    (tmp_path / "a.idx").write_bytes(
        head + lens.tobytes() + ptrs.tobytes() + np.arange(len(docs) + 1, dtype=np.int64).tobytes()
    )
    forebay.index.tokens(str(tmp_path / "ds"), str(tmp_path / "a.bin"))
    pipe = _pipe(str(tmp_path / "ds"), 1)
    shared = pipe._shared_token_plan()
    assert shared.packs == 1  # (the first pass fixes a training epoch's length)
    n = pipe._steps(0)
    assert n > 200
    pipe.view(steps=2 * n)
    view = pipe._packed_view(steps=2 * n, start=0)
    assert (
        shared.packs == len(set(view["source_epoch"].tolist())) == 3
    )  # (training epoch 1 reaches source epoch 2)
    for e in range(2):
        pipe._epoch_bounds(e)
        _epoch(pipe, e)
    packs = shared.packs
    assert packs <= 4 and shared.repacks == 0
    pipe.resources()
    assert (shared.packs, shared.repacks) == (packs, 0)


def test_a_view_needs_packing(corpus: str) -> None:
    plan = forebay.Plan(
        forebay.Dataset(corpus), global_batch_size=1, seed=0, units=forebay.TokenWindows(SEQ)
    )
    with pytest.raises(ValueError, match="packed documents"):
        forebay.Pipeline(plan, forebay.Tokens()).to_numpy()._packed_view(steps=1)
