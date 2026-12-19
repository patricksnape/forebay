"""Joint image and clip batches (Wan-style), planned from the manifest alone and checked against an independent
plain-Python computation over the same manifest.

Two ranks end an epoch with a bucket incomplete: both run the same steps, a partial batch's empty slots and a
filler rank's batch weigh nothing, the weights make the ranks' losses sum to the step's mean, and a plan built afresh
names the same samples at any step. Every rank's part of a step is images or clips, a mixture counts samples,
the planned cost is frames x height x width with the frames from the unit alone, and a sample over the budget
raises. `forebay._media` is private until the API switch."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import _media

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

#: The buckets, (height, width), the clip's frames, and each rank's pixel budget: two clips, or 162 images.
BUCKETS = ((480, 832), (832, 480))
FRAMES = 81
PIXELS = 2 * FRAMES * 480 * 832


def _rows() -> dict[str, list[Any]]:
    """43 images and 25 videos (4 of them shorter than a clip), landscape and portrait, sizes near the buckets."""
    out: dict[str, list[Any]] = {"width": [], "height": [], "frames": [], "kind": []}
    for r in range(68):
        video = r % 8 in (1, 4, 6)
        portrait = r % 3 == 0
        w, h = (470 + r % 7, 820 + r % 11) if portrait else (830 + r % 5, 478 + r % 9)
        out["width"].append(w)
        out["height"].append(h)
        out["frames"].append((40 if r % 17 == 4 else 81 + 3 * r) if video else 1)
        out["kind"].append("video" if video else "image")
    return out


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> str:
    root = tmp_path_factory.mktemp("media")
    (root / "x.bin").write_bytes(b"x")
    rows = _rows()
    rows["media"] = [str(root / "x.bin")] * len(rows["width"])
    forebay.index.table(str(root / "ds"), rows, files={"media": forebay.index.File()})
    return str(root / "ds")


def _plan(ds: str, world: int = 2, batch: int = 16, **kw: Any) -> _media.MediaPlan:
    plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=batch, world_size=world, seed=kw.pop("seed", 5), **kw)
    return _media.MediaPlan(plan, _media.Clips(FRAMES), (_media.Buckets(BUCKETS), _media.PixelBudget(PIXELS)))


# ------------------------------------------------------------------------------------- the independent reference


def _keys(ds: str) -> list[tuple[int, int] | None]:
    """Each row's (medium, bucket) from the manifest: an image (at most one frame) or a clip, the bucket nearest its
    aspect ratio; `None` for a video shorter than the clip."""
    a = forebay.attributes(forebay.Dataset(ds))
    out: list[tuple[int, int] | None] = []
    for w, h, f in zip(a["width"].tolist(), a["height"].tolist(), a["frames"].tolist()):
        if 1 < f < FRAMES:
            out.append(None)
            continue
        d = [abs(math.log(bh / bw) - math.log(h / w)) for bh, bw in BUCKETS]
        out.append((0 if f <= 1 else 1, d.index(min(d))))
    return out


def _capacity(medium: int, bucket: int, local: int) -> int:
    h, w = BUCKETS[bucket]
    return min(local, PIXELS // ((1 if medium == 0 else FRAMES) * h * w))


def reference(keys: list[tuple[int, int] | None], order: list[int], first: int, world: int,
              local: int) -> list[list[tuple[int, int, list[tuple[int, int, bool]]]]]:
    """An epoch's steps from its stream (`order`: the row of each position from `first` on): per step, per rank,
    (medium, bucket, [(row, position, real) per slot])."""
    queues: dict[tuple[int, int], list[tuple[int, int]]] = {}
    batches: dict[int, list[tuple[int, list[tuple[int, int]]]]] = {0: [], 1: []}
    steps: list[tuple[int, list[tuple[int, list[tuple[int, int]]]]]] = []

    def add(medium: int, bucket: int, items: list[tuple[int, int]]) -> None:
        batches[medium].append((bucket, items))
        if len(batches[medium]) == world:
            steps.append((medium, batches[medium]))
            batches[medium] = []

    for i, row in enumerate(order):
        k = keys[row]
        assert k is not None
        q = queues.setdefault(k, [])
        q.append((row, first + i))
        if len(q) == _capacity(*k, local):
            add(*k, q)
            queues[k] = []
    for k, q in sorted(((k, q) for k, q in queues.items() if q), key=lambda kq: kq[1][0][1]):
        add(*k, q)
    for medium, bs in sorted(((m, bs) for m, bs in batches.items() if bs), key=lambda mb: mb[1][0][1][0][1]):
        steps.append((medium, bs))
    out = []
    for medium, bs in steps:
        ranks = []
        for bucket, items in bs:
            cap = _capacity(medium, bucket, local)
            ranks.append((medium, bucket, [(*items[i % len(items)], i < len(items)) for i in range(cap)]))
        while len(ranks) < world:
            m, b, slots = ranks[-1]
            ranks.append((m, b, [(r, p, False) for r, p, _ in slots]))
        out.append(ranks)
    return out


def _as_steps(v: dict[str, np.ndarray]) -> list[list[tuple[int, int, list[tuple[int, int, bool]]]]]:
    """The native view in the reference's form."""
    out: list[list[tuple[int, int, list[tuple[int, int, bool]]]]] = []
    for t in np.unique(v["step"]):
        st = v["step"] == t
        ranks = []
        for r in np.unique(v["rank"][st]):
            sel = st & (v["rank"] == r)
            ranks.append((int(v["medium"][sel][0]), int(v["bucket"][sel][0]),
                          list(zip(v["row"][sel].tolist(), v["position"][sel].tolist(), v["real"][sel].tolist()))))
        out.append(ranks)
    return out


def _epoch_view(mp: _media.MediaPlan, e: int) -> dict[str, np.ndarray]:
    a, b = mp.epoch_bounds(e)
    return mp.view(b - a, a)


# ------------------------------------------------------------------------------------- tests


@pytest.mark.parametrize("shuffle", [forebay.Shuffle.NONE, forebay.Shuffle.GLOBAL])
def test_two_ranks_match_the_reference_to_each_epoch_end(ds: str, shuffle: forebay.Shuffle) -> None:
    """Every step of two epochs equals the reference computed from the manifest and the epoch's stream (the storage
    order unshuffled), the last steps included: a bucket left incomplete is a partial batch whose empty slots are
    fillers, and a medium's last step on the other rank is a filler batch."""
    mp = _plan(ds, shuffle=shuffle)
    keys = _keys(ds)
    first = 0
    for e in range(2):
        order = mp._native.order(e)
        if shuffle is forebay.Shuffle.NONE:
            assert order == [r for r, k in enumerate(keys) if k is not None]
        v = _epoch_view(mp, e)
        assert _as_steps(v) == reference(keys, order, first, 2, 8), e
        assert mp.samples(e) == int(v["real"].sum()) == len(order)
        first += len(order)
    last = _as_steps(_epoch_view(mp, 0))[-2:]
    assert any(not s[2] for st in last for _, _, slots in st for s in slots), "the epoch ends with fillers"


def test_steps_weights_and_loss_at_the_epoch_end(ds: str) -> None:
    """Both ranks run every step; fillers weigh 0, each step's weights sum to 1, and the ranks' weighted losses sum
    to the mean loss of the step's real samples."""
    mp = _plan(ds)
    v = _epoch_view(mp, 0)
    steps = np.unique(v["step"])
    assert (v["weight"][~v["real"]] == 0).all() and (v["weight"][v["real"]] > 0).all()
    loss = v["row"].astype(float) * 0.37 + 1.0  # (a stand-in per-sample loss)
    for t in steps:
        st = v["step"] == t
        assert sorted(np.unique(v["rank"][st]).tolist()) == [0, 1], t
        assert math.isclose(float(v["weight"][st].sum()), 1.0)
        per_rank = [float((v["weight"] * loss)[st & (v["rank"] == r)].sum()) for r in (0, 1)]
        assert math.isclose(sum(per_rank), float(loss[st & v["real"]].mean()))
        assert len(np.unique(v["medium"][st])) == 1, "a step is images or clips on every rank"
    assert (~v["real"]).any()


def test_a_fresh_plan_names_the_same_samples_at_any_step(ds: str) -> None:
    """A resumed plan (built afresh) gives the same addresses at the last steps of epoch 0, the first of epoch 1
    and further on; and the draw keys depend on the use alone, not on the ranks."""
    mp = _plan(ds, shuffle=forebay.Shuffle.GLOBAL)
    a, b = mp.epoch_bounds(1)
    for s in (b - 1, a, a - 1, 0, b + 3):
        again = _plan(ds, shuffle=forebay.Shuffle.GLOBAL)
        assert {k: x.tolist() for k, x in again.view(2, s).items()} == {k: x.tolist() for k, x in mp.view(2, s).items()}
    one = _plan(ds, world=1, shuffle=forebay.Shuffle.GLOBAL)
    v1, v2 = one.view(one.epoch_bounds(1)[1]), mp.view(b)
    draw1 = dict(zip(v1["position"].tolist(), v1["draw"].tolist()))
    assert all(draw1[p] == d for p, d in zip(v2["position"].tolist(), v2["draw"].tolist()) if p in draw1)


def test_a_mixture_counts_samples_and_the_view_reports_both_shares(ds: str) -> None:
    """With 30% of the samples images, the images' share of samples is 30% and their share of steps follows from
    the batch sizes (8 images or 2 clips per rank), both as the reference counts them."""
    mp = _plan(ds, shuffle=forebay.Shuffle.GLOBAL, weights=forebay.Mixture("kind", proportion={"image": 0.3}))
    keys = _keys(ds)
    first = 0
    for e in range(3):
        order = mp._native.order(e)
        ref = reference(keys, order, first, 2, 8)
        first += len(order)
        images = sum(keys[r] is not None and keys[r][0] == 0 for r in order)  # type: ignore[index]
        shares = mp.shares(e)
        assert shares[_media.Medium.IMAGE][0] == pytest.approx(images / len(order))
        assert shares[_media.Medium.IMAGE][1] == pytest.approx(sum(st[0][0] == 0 for st in ref) / len(ref))
        assert abs(images / len(order) - 0.3) < 0.1
        assert mp.steps(e) == len(ref)


def test_cost_is_planned_frames_by_size_from_the_unit(ds: str) -> None:
    """A clip costs the unit's frames x its bucket's size, whatever its video's length; an image one frame."""
    v = _epoch_view(_plan(ds), 0)
    a = forebay.attributes(forebay.Dataset(ds))
    clip = v["medium"] == _media.Medium.CLIP
    assert (v["frames"][clip] == FRAMES).all() and (v["frames"][~clip] == 1).all()
    assert len(np.unique(a["frames"][v["row"][clip]])) > 1
    assert (v["cost"] == v["frames"] * v["height"] * v["width"]).all()
    assert {(int(h), int(w)) for h, w in zip(v["height"], v["width"])} <= set(BUCKETS)
    for t in np.unique(v["step"]):
        for r in (0, 1):
            sel = (v["step"] == t) & (v["rank"] == r)
            assert int(v["cost"][sel].sum()) <= PIXELS


def test_a_sample_over_the_pixel_budget_raises(ds: str) -> None:
    plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=16, world_size=2)
    with pytest.raises(ValueError, match="over the pixel budget"):
        _media.MediaPlan(plan, _media.Clips(FRAMES), (_media.Buckets(BUCKETS), _media.PixelBudget(PIXELS // 3)))
    with pytest.raises(ValueError, match="spatial"):
        _media.Buckets(((FRAMES, 480, 832),))  # type: ignore[arg-type]


def test_without_sizes_the_plan_raises(tmp_path: Path) -> None:
    (tmp_path / "x.bin").write_bytes(b"x")
    forebay.index.table(str(tmp_path / "ds"), {"media": [str(tmp_path / "x.bin")]},
                        files={"media": forebay.index.File()})
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=2)
    with pytest.raises(ValueError, match="records no sizes"):
        _media.MediaPlan(plan, _media.Clips(FRAMES), (_media.Buckets(BUCKETS), _media.PixelBudget(PIXELS)))
