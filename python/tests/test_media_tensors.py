"""Cached tensors of a media plan's steps: the tensor engine reads every step, each tensor of its
key's shape (Wan latents `[C, F', H', W']`, three axes varying with the key (frames, height, width),
fixed within it), with a ragged column beside it, on the CPU and on CUDA, stored raw and compressed.

Checked against plain Python: each row's key from its own columns (its frames and size, at a
bucket's size already), each step's rows grouped by that key, the latent's shape from the row's
lengths and its values from the row's number. A pipeline started at a later step and the other rank
deliver their part of the plan."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any

from dataclasses import replace

import numpy as np
import pytest

import forebay
from forebay import _bind, _media, writer
from forebay.options import Codec, DType

GPU = os.environ.get("FOREBAY_GPU_TESTS") == "1"
DEVICES = [None, pytest.param(0, marks=pytest.mark.skipif(not GPU, reason="FOREBAY_GPU_TESTS=1"))]

SIZES = ((32, 48), (48, 32))
TIERS = (9, 5)
BATCH = {(f, h, w): {1: 4, 9: 2, 5: 3}[f] for f in (1, *TIERS) for h, w in SIZES}
C, T5 = 4, 8
# Its Kind: (C, None, None, None), each row's lengths recorded by the writer.
LATENT = forebay.Tensor("latent")
TEXT = forebay.Tensor("t5", pad=6)


def _row(r: int) -> tuple[int, int, int]:
    """Row r's (frames, height, width): every third a clip of a tier, the others images; half
    landscape."""
    h, w = SIZES[r % 2]
    return (TIERS[(r // 3) % 2] if r % 3 == 0 else 1), h, w


def _lengths(f: int, h: int, w: int) -> tuple[int, int, int]:
    """A Wan VAE's latent lengths: frames 4k + 1 -> k + 1, 8x smaller spatially."""
    return (f - 1) // 4 + 1, h // 8, w // 8


def _latent(r: int, shape: tuple[int, ...]) -> np.ndarray:
    return (r + np.arange(int(np.prod(shape))).reshape(shape) % 7 / 8).astype(np.float16)


def _text(r: int) -> np.ndarray:
    return np.full((r % 5 + 1, T5), r, np.float16)


def _write(out: Path, n: int = 30, codec: Codec = Codec.RAW, bad: int | None = None) -> str:
    """`n` cached rows: sizes, frames, the latent (its shape varies on three axes) and a ragged text
    embedding. `bad`: a row whose latent lengths are not its key's."""
    cols: dict[str, list[Any]] = {k: [] for k in ("width", "height", "frames", "latent", "t5")}
    for r in range(n):
        f, h, w = _row(r)
        lf, lh, lw = _lengths(f, h, w)
        if r == bad:
            lh += 1
        for k, v in zip(("width", "height", "frames"), (w, h, f)):
            cols[k].append(v)
        cols["latent"].append(_latent(r, (C, lf, lh, lw)))
        cols["t5"].append(_text(r))
    schema = {k: np.int64 for k in ("width", "height", "frames")}
    schema |= {
        "latent": writer.Tensor(DType.FLOAT16, (C, None, None, None), codec=codec),
        "t5": writer.Tensor(DType.FLOAT16, (None, T5), codec=codec),
    }
    writer.write(str(out), schema, [cols])
    return str(out)


@pytest.fixture(scope="module", params=[Codec.RAW, Codec.FBZC], ids=["raw", "fbzc"])
def ds(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> str:
    return _write(tmp_path_factory.mktemp("media-tensors") / "ds", codec=request.param)


def _plan(
    ds: str, world: int = 1, rank: int = 0, last: forebay.Last = forebay.Last.WRAP
) -> _media.MediaPlan:
    plan = forebay.Plan(
        forebay.Dataset(ds), global_batch_size=4, world_size=world, rank=rank, seed=5, last=last
    )
    return _bind.media_plan(
        replace(
            plan,
            units=forebay.Clips(frames=TIERS, column="latent"),
            batching=forebay.Buckets(sizes=SIZES, batch=BATCH),
        )
    )


def _pipe(mp: _media.MediaPlan, device: int | None) -> forebay.Pipeline:
    p = forebay.Pipeline(mp.plan, LATENT, TEXT)
    return p.to_numpy() if device is None else p.to_numpy(device=device)


def _host(x: Any) -> np.ndarray:
    return x if isinstance(x, np.ndarray) else np.asarray(x.numpy())


def _check(mp: _media.MediaPlan, got: list[tuple[int, dict[str, Any]]], rank: int) -> None:
    """Each step: its rows are the plan's, all of one key by their own columns, that key's batch
    size, and each tensor holds the rows' values at the key's shape."""
    for s, b in got:
        v = mp.view(1, s)
        mine = v["rank"] == rank
        rows = b["row"].tolist()
        assert rows == v["row"][mine].tolist(), s
        assert b["real"].tolist() == v["real"][mine].tolist() and np.allclose(
            b["weight"], v["weight"][mine]
        )
        keys = {_row(r) for r in rows}
        assert len(keys) == 1, (s, keys)
        key = keys.pop()
        assert b["frames"] == key[0] and b["medium"] == int(key[0] > 1)
        shape = (C, *_lengths(*key))
        lat = _host(b["latent"])
        assert lat.shape == (BATCH[key], *shape), (s, lat.shape)
        text, lens = _host(b["t5"]), np.asarray(b["t5_len"])
        assert text.shape == (BATCH[key], 6, T5)
        for i, r in enumerate(rows):
            np.testing.assert_array_equal(lat[i], _latent(r, shape), err_msg=f"step {s} row {r}")
            want = _text(r)
            assert lens[i] == len(want)
            np.testing.assert_array_equal(text[i, : len(want)], want)
            assert not text[i, len(want) :].any()


@pytest.mark.parametrize("device", DEVICES)
def test_each_step_holds_its_keys_tensors(ds: str, device: int | None) -> None:
    """Two epochs under WRAP, step by step; under PARTIAL an epoch delivers every row once as a real
    slot, so the per-key counts are plain Python's grouping of the rows."""
    mp = _plan(ds)
    got = [x for e in range(2) for x in _pipe(mp, device).epoch(e)]
    assert [s for s, _ in got] == list(range(mp.epoch_bounds(1)[1]))
    assert {b["frames"] for _, b in got} == {1, *TIERS}
    _check(mp, got, 0)
    part = _plan(ds, last=forebay.Last.PARTIAL)
    got = list(_pipe(part, device).epoch(0))
    _check(part, got, 0)
    real = Counter(
        _row(r) for _, b in got for r, ok in zip(b["row"].tolist(), b["real"].tolist()) if ok
    )
    n = len(forebay.attributes(forebay.Dataset(ds))["frames"])
    assert real == Counter(_row(r) for r in range(n))


def test_a_resume_and_the_other_rank_deliver_their_plan(ds: str) -> None:
    mp = _plan(ds)
    it = _pipe(mp, None).steps(start_step=4)
    _check(mp, [next(it) for _ in range(5)], 0)
    it.close()
    two = _plan(ds, world=2, rank=1)
    it = _pipe(two, None).steps(start_step=0)
    _check(two, [next(it) for _ in range(6)], 1)
    it.close()


def test_the_key_must_fix_the_shape(tmp_path: Path) -> None:
    """A row whose lengths differ from its key's other rows is refused when the pipeline is made,
    naming both."""
    mp = _plan(_write(tmp_path / "ds", bad=3))
    with pytest.raises(
        ValueError,
        match=(
            r"key \(5, 48, 32\) holds rows of lengths \(2, 6, 4\) \(row 9\) "
            r"and \(2, 7, 4\) \(row 3\)"
        ),
    ):
        forebay.Pipeline(mp.plan, LATENT)
    with pytest.raises(ValueError, match="no column 'lat_t' sizes"):
        forebay.Pipeline(
            mp.plan,
            forebay.Tensor("latent", dtype=DType.FLOAT16, shape=(C, None), sizes=("lat_t",)),
        )
    with pytest.raises(ValueError, match="read alone"):
        forebay.Pipeline(mp.plan, forebay.Image("image"), TEXT)
    with pytest.raises(ValueError, match="one sizing column per None axis"):
        forebay.Pipeline(
            mp.plan,
            forebay.Tensor("latent", dtype=DType.FLOAT16, shape=(C, None, None), sizes=("lat_f",)),
        )
    with pytest.raises(ValueError, match="does not vary"):
        forebay.Pipeline(
            mp.plan,
            forebay.Tensor("t5", dtype=DType.FLOAT16, shape=(None, T5), sizes=("n",), pad=6),
        )
