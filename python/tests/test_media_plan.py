"""Joint image and clip batches (Wan-style), planned from the manifest alone and checked against an
independent plain-Python computation over the same manifest.

A video row's clip has the longest frame-count tier it holds (a shorter video is never used); each
key (frames, height, width) has its own batch size. Two ranks end an epoch with keys incomplete:
under `Last.WRAP` the leftovers carry into the next epoch with no filler, under `Last.PARTIAL` the
last batches are completed with fillers that weigh nothing, and under `Last.DROP` they are dropped.
Both ranks run the same steps, the weights make the ranks' losses sum to the step's mean, and a plan
built afresh names the same samples at any step. Every rank's part of a step is images or clips, and
a mixture counts samples. `forebay._media` is private until the API switch."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from dataclasses import replace

import numpy as np
import pytest

import forebay
from forebay import _bind, _media

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

#: The buckets, (height, width), the clips' frame-count tiers, and each key's batch size per rank.
SIZES = ((480, 832), (832, 480))
TIERS = (81, 49, 17)
BATCH = {(f, h, w): {1: 8, 81: 2, 49: 3, 17: 5}[f] for f in (1, *TIERS) for h, w in SIZES}


def _rows() -> dict[str, list[Any]]:
    """43 images and 25 videos of various lengths (some shorter than every tier), landscape and
    portrait."""
    out: dict[str, list[Any]] = {"width": [], "height": [], "frames": [], "kind": []}
    for r in range(68):
        video = r % 8 in (1, 4, 6)
        portrait = r % 3 == 0
        w, h = (470 + r % 7, 820 + r % 11) if portrait else (830 + r % 5, 478 + r % 9)
        out["width"].append(w)
        out["height"].append(h)
        out["frames"].append((10 if r % 17 == 4 else 20 + 5 * r) if video else 1)
        out["kind"].append("video" if video else "image")
    return out


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> str:
    root = tmp_path_factory.mktemp("media")
    (root / "x.bin").write_bytes(b"x")
    rows = _rows()
    rows["media"] = [str(root / "x.bin")] * len(rows["width"])
    forebay.index.table(str(root / "ds"), rows, file_columns={"media": forebay.index.File()})
    return str(root / "ds")


def _plan(
    ds: str, world: int = 2, last: forebay.Last = forebay.Last.PARTIAL, **kw: Any
) -> _media.MediaPlan:
    plan = forebay.Plan(
        forebay.Dataset(ds),
        global_batch_size=16,
        world_size=world,
        seed=kw.pop("seed", 5),
        last=last,
        **kw,
    )
    return _bind.media_plan(
        replace(
            plan,
            units=forebay.Clips(frames=TIERS),
            batching=forebay.Buckets(sizes=SIZES, batch=BATCH),
        )
    )


# ----------------------------------------------------------------------- the independent reference


def _keys(ds: str) -> list[tuple[int, int] | None]:
    """Each row's (frames, bucket) from the manifest: an image (at most one frame) or the longest
    tier the video holds, the bucket nearest its aspect ratio; `None` for a video shorter than every
    tier."""
    a = forebay.attributes(forebay.Dataset(ds))
    out: list[tuple[int, int] | None] = []
    for w, h, f in zip(a["width"].tolist(), a["height"].tolist(), a["frames"].tolist()):
        tier = 1 if f <= 1 else next((t for t in sorted(TIERS, reverse=True) if t <= f), None)
        if tier is None:
            out.append(None)
            continue
        d = [abs(math.log(bh / bw) - math.log(h / w)) for bh, bw in SIZES]
        out.append((int(tier), d.index(min(d))))
    return out


def _batch(key: tuple[int, int]) -> int:
    f, b = key
    return BATCH[(f, *SIZES[b])]


Steps = list[list[tuple[int, int, int, list[tuple[int, int, bool]]]]]


def reference(
    keys: list[tuple[int, int] | None],
    stream: list[tuple[int, int]],
    world: int,
    last: forebay.Last,
    carry: Any = None,
) -> tuple[Steps, Any]:
    """An epoch's steps from its stream (`stream`: (row, position) per use, in order) and what the
    epoch before left: per step, per rank, (medium, frames, bucket,
    [(row, position, real) per slot]); and what it leaves."""
    queues: dict[tuple[int, int], list[tuple[int, int]]]
    pending: dict[int, list[tuple[tuple[int, int], list[tuple[int, int]]]]]
    queues, pending = carry if carry is not None else ({}, {0: [], 1: []})
    queues = {k: list(v) for k, v in queues.items()}
    pending = {m: list(v) for m, v in pending.items()}
    steps: list[tuple[int, list[tuple[tuple[int, int], list[tuple[int, int]]]]]] = []

    def add(key: tuple[int, int], items: list[tuple[int, int]]) -> None:
        m = 0 if key[0] == 1 else 1
        pending[m].append((key, items))
        if len(pending[m]) == world:
            steps.append((m, pending[m]))
            pending[m] = []

    for row, pos in stream:
        k = keys[row]
        assert k is not None
        q = queues.setdefault(k, [])
        q.append((row, pos))
        if len(q) == _batch(k):
            add(k, q)
            queues[k] = []
    left = None
    if last is forebay.Last.WRAP:
        left = ({k: q for k, q in queues.items() if q}, pending)
    elif last is forebay.Last.PARTIAL:
        for k, q in sorted(((k, q) for k, q in queues.items() if q), key=lambda kq: kq[1][0][1]):
            add(k, q)
        for m, bs in sorted(
            ((m, bs) for m, bs in pending.items() if bs), key=lambda mb: mb[1][0][1][0][1]
        ):
            steps.append((m, bs))
    out: Steps = []
    for m, bs in steps:
        ranks = []
        for key, items in bs:
            cap = _batch(key)
            ranks.append(
                (m, key[0], key[1], [(*items[i % len(items)], i < len(items)) for i in range(cap)])
            )
        while len(ranks) < world:
            mm, f, b, slots = ranks[-1]
            ranks.append((mm, f, b, [(r, p, False) for r, p, _ in slots]))
        out.append(ranks)
    return out, left


def _as_steps(v: dict[str, np.ndarray]) -> Steps:
    """The native view in the reference's form."""
    out: Steps = []
    for t in np.unique(v["step"]):
        st = v["step"] == t
        ranks = []
        for r in np.unique(v["rank"][st]):
            sel = st & (v["rank"] == r)
            ranks.append(
                (
                    int(v["medium"][sel][0]),
                    int(v["frames"][sel][0]),
                    int(v["bucket"][sel][0]),
                    list(
                        zip(
                            v["row"][sel].tolist(),
                            v["position"][sel].tolist(),
                            v["real"][sel].tolist(),
                        )
                    ),
                )
            )
        out.append(ranks)
    return out


def _epoch_view(mp: _media.MediaPlan, e: int) -> dict[str, np.ndarray]:
    a, b = mp.epoch_bounds(e)
    return mp.view(b - a, a)


def _stream(mp: _media.MediaPlan, e: int, first: int) -> list[tuple[int, int]]:
    order = mp._native.order(e)
    return [(r, first + i) for i, r in enumerate(order)]


# ------------------------------------------------------------------------------------- tests


@pytest.mark.parametrize("last", [forebay.Last.WRAP, forebay.Last.PARTIAL, forebay.Last.DROP])
@pytest.mark.parametrize("shuffle", [forebay.Shuffle.NONE, forebay.Shuffle.GLOBAL])
def test_two_ranks_match_the_reference_over_three_epochs(
    ds: str, shuffle: forebay.Shuffle, last: forebay.Last
) -> None:
    """Every step of three epochs equals the reference computed from the manifest and each epoch's
    stream (the storage order unshuffled), each epoch's end included: carried, padded with fillers
    or dropped by `last`."""
    mp = _plan(ds, shuffle=shuffle, last=last)
    keys = _keys(ds)
    first, carry = 0, None
    for e in range(3):
        stream = _stream(mp, e, first)
        if shuffle is forebay.Shuffle.NONE:
            assert [r for r, _ in stream] == [r for r, k in enumerate(keys) if k is not None]
        want, carry = reference(keys, stream, 2, last, carry)
        v = _epoch_view(mp, e)
        assert _as_steps(v) == want, e
        real = int(v["real"].sum())
        assert mp.samples(e) == (real if last is forebay.Last.DROP else len(stream))
        if last is forebay.Last.WRAP:
            assert v["real"].all(), "no filler under Last.WRAP"
            assert e == 0 or (v["sample_epoch"] < e).any(), (
                "the epoch before's leftovers lead the epoch"
            )
        first += len(stream)
    if last is forebay.Last.PARTIAL:
        v = _epoch_view(mp, 0)
        assert (~v["real"]).any(), "the epoch ends with fillers"


def test_wrap_delivers_every_sample_once_across_epochs(ds: str) -> None:
    """Under `Last.WRAP`, the steps of epochs 0 to 3 deliver each position once and in stream order
    per key, and the samples left after them are fewer than one batch per key, plus a step's worth
    of batches per medium."""
    mp = _plan(ds, shuffle=forebay.Shuffle.GLOBAL, last=forebay.Last.WRAP)
    _, b = mp.epoch_bounds(3)
    v = mp.view(b)
    pos = v["position"]
    assert len(np.unique(pos)) == len(pos)
    total = sum(mp.samples(e) for e in range(4))
    keys = _keys(ds)
    per_key = {k: _batch(k) for k in keys if k is not None}
    assert total - len(pos) < sum(per_key.values()) + 2 * max(per_key.values()) * 2


def test_steps_weights_and_loss_at_the_epoch_end(ds: str) -> None:
    """Both ranks run every step; fillers weigh 0, each step's weights sum to 1, and the ranks'
    weighted losses sum to the mean loss of the step's real samples."""
    for last in (forebay.Last.PARTIAL, forebay.Last.WRAP):
        mp = _plan(ds, last=last)
        v = _epoch_view(mp, 0)
        assert (v["weight"][~v["real"]] == 0).all() and (v["weight"][v["real"]] > 0).all()
        loss = v["row"].astype(float) * 0.37 + 1.0  # (a stand-in per-sample loss)
        for t in np.unique(v["step"]):
            st = v["step"] == t
            assert sorted(np.unique(v["rank"][st]).tolist()) == [0, 1], t
            assert math.isclose(float(v["weight"][st].sum()), 1.0)
            per_rank = [float((v["weight"] * loss)[st & (v["rank"] == r)].sum()) for r in (0, 1)]
            assert math.isclose(sum(per_rank), float(loss[st & v["real"]].mean()))
            assert len(np.unique(v["medium"][st])) == 1, "a step is images or clips on every rank"
            for r in (0, 1):
                sel = st & (v["rank"] == r)
                key = (int(v["frames"][sel][0]), int(v["height"][sel][0]), int(v["width"][sel][0]))
                assert sel.sum() == BATCH[key], "a rank's batch is its key's batch size"


@pytest.mark.parametrize("last", [forebay.Last.WRAP, forebay.Last.PARTIAL])
def test_a_fresh_plan_names_the_same_samples_at_any_step(ds: str, last: forebay.Last) -> None:
    """A resumed plan (built afresh) gives the same addresses at the last steps of epoch 0, the
    first of epoch 1 and further on; and the draw keys depend on the use alone, not on the ranks."""
    mp = _plan(ds, shuffle=forebay.Shuffle.GLOBAL, last=last)
    a, b = mp.epoch_bounds(1)
    for s in (b - 1, a, a - 1, 0, b + 3):
        again = _plan(ds, shuffle=forebay.Shuffle.GLOBAL, last=last)
        assert {k: x.tolist() for k, x in again.view(2, s).items()} == {
            k: x.tolist() for k, x in mp.view(2, s).items()
        }
    one = _plan(ds, world=1, shuffle=forebay.Shuffle.GLOBAL, last=last)
    v1, v2 = one.view(one.epoch_bounds(1)[1]), mp.view(b)
    draw1 = dict(zip(v1["position"].tolist(), v1["draw"].tolist()))
    assert all(
        draw1[p] == d for p, d in zip(v2["position"].tolist(), v2["draw"].tolist()) if p in draw1
    )


def test_a_mixture_counts_samples_and_the_view_reports_both_shares(ds: str) -> None:
    """With 30% of the samples images, the images' share of samples is about 30% and their share of
    steps follows from the batch sizes, both as the reference counts them."""
    mp = _plan(
        ds,
        shuffle=forebay.Shuffle.GLOBAL,
        weights=forebay.Mixture("kind", proportion={"image": 0.3}),
    )
    keys = _keys(ds)
    first = 0
    for e in range(3):
        stream = _stream(mp, e, first)
        ref, _ = reference(keys, stream, 2, forebay.Last.PARTIAL)
        first += len(stream)
        images = sum(keys[r] is not None and keys[r][0] == 1 for r, _ in stream)  # type: ignore[index]
        shares = mp.shares(e)
        assert shares[_media.Medium.IMAGE][0] == pytest.approx(images / len(stream))
        assert shares[_media.Medium.IMAGE][1] == pytest.approx(
            sum(st[0][0] == 0 for st in ref) / len(ref)
        )
        assert abs(images / len(stream) - 0.3) < 0.1
        assert mp.steps(e) == len(ref)


def test_tiers_and_keys_come_from_the_manifest(ds: str) -> None:
    """A clip's frames are its tier, whatever its video's length; an image's one; the cost frames x
    size."""
    mp = _plan(ds)
    v = _epoch_view(mp, 0)
    a = forebay.attributes(forebay.Dataset(ds))
    clip = v["medium"] == _media.Medium.CLIP
    assert set(v["frames"][clip].tolist()) == set(TIERS) and (v["frames"][~clip] == 1).all()
    f = a["frames"][v["row"][clip]]
    assert (f >= v["frames"][clip]).all()
    assert (v["cost"] == v["frames"] * v["height"] * v["width"]).all()
    assert {(int(h), int(w)) for h, w in zip(v["height"], v["width"])} <= set(SIZES)
    keys = _keys(ds)
    assert [k if k[0] else None for k in mp.keys()] == [
        None if k is None else (k[0], *SIZES[k[1]]) for k in keys
    ]


def test_tiers_held_at_a_frame_rate() -> None:
    """At `fps`, a clip of n frames fits a video whose last frame is no earlier than the clip's:
    (n - 1) / fps <= (frames - 1) / video_fps."""
    c = forebay.Clips(frames=(81, 49), fps=16.0)
    assert c.tiers == (81, 49)
    held = c.frames_held(np.asarray([126, 125, 1, 200]), np.asarray([25.0, 25.0, 0.0, 30.0]))
    assert held.tolist() == [81, 80, 1, 107]
    with pytest.raises(ValueError, match="not both"):
        forebay.Clips(frames=81, stride=2, fps=16.0)


def test_a_key_without_a_batch_size_raises(ds: str) -> None:
    plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=16, world_size=2)
    table = {k: n for k, n in BATCH.items() if k[0] != 49}
    with pytest.raises(ValueError, match=r"no batch size for the keys .*\(49, "):
        replace(
            plan,
            units=forebay.Clips(frames=TIERS),
            batching=forebay.Buckets(sizes=SIZES, batch=table),
        ).steps()
    with pytest.raises(ValueError, match="spatial"):
        forebay.Buckets(sizes=((81, 480, 832),), batch=BATCH)
    with pytest.raises(ValueError, match="keys"):
        forebay.Buckets(sizes=SIZES, batch={(81, 100, 100): 2})


def test_without_sizes_the_plan_raises(tmp_path: Path) -> None:
    (tmp_path / "x.bin").write_bytes(b"x")
    forebay.index.table(
        str(tmp_path / "ds"),
        {"media": [str(tmp_path / "x.bin")]},
        file_columns={"media": forebay.index.File()},
    )
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=2)
    with pytest.raises(ValueError, match="records no sizes"):
        replace(
            plan,
            units=forebay.Clips(frames=TIERS),
            batching=forebay.Buckets(sizes=SIZES, batch=BATCH),
        ).steps()
