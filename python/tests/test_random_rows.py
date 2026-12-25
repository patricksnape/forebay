"""`RandomRows` (a sample is random rows of a group) and `RandomSize` (one image size per step).

Reference: every image's colour encodes its row, and every tensor holds its row's number, so a
batch shows which rows it holds without the engines' own bookkeeping."""

from __future__ import annotations

import os
from collections import Counter
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay

SIZES = ((32, 32), (16, 32), (24, 32))
#: Rows per scene.
SCENES = (3, 5, 6, 7, 8, 6, 5, 9, 4, 6)
SCENE_OF = np.repeat(np.arange(len(SCENES)), SCENES)
GPU = os.environ.get("FOREBAY_GPU_TESTS") == "1"
DEVICES = [None, *(["cuda:0"] if GPU else [])]


def write(root: Any, bad: tuple[int, ...] = ()) -> str:
    order = np.random.default_rng(1).permutation(len(SCENE_OF))
    table: dict[str, list[Any]] = {"image": [], "pose": [], "scene": [], "number": []}
    for i in order:
        rgb = np.full((40, 40, 3), (int(i) * 4, 255 - int(i) * 4, 128), np.uint8)
        path, pose = root / f"{i}.png", root / f"{i}.bin"
        Image.fromarray(rgb).save(path)
        if i in bad:
            path.write_bytes(path.read_bytes()[:40])
        pose.write_bytes(np.full((2, 3), i, np.float32).tobytes())
        table["image"].append(str(path))
        table["pose"].append(str(pose))
        table["scene"].append(f"scene{SCENE_OF[i]}")
        table["number"].append(int(i))
    file = forebay.index.File()
    forebay.index.table(str(root / "ds"), table, file_columns={"image": file, "pose": file})
    return str(root / "ds")


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> str:
    return write(tmp_path_factory.mktemp("random-rows"))


def plan(ds: str, count: Any = (2, 5), max_rows: int | None = 12, **kw: Any) -> forebay.Plan:
    units = forebay.RandomRows("scene", count=count, max_rows=max_rows)
    return forebay.Plan(
        forebay.Dataset(ds), **{"global_batch_size": 4, "seed": 2, "units": units, **kw}
    )


POSE = forebay.Tensor("pose", dtype=forebay.DType.FLOAT32, shape=(2, 3))


def pipe(p: forebay.Plan, *sources: Any, resize: Any = (32, 32)) -> forebay.Pipeline:
    sources = sources or (POSE, forebay.Fields("number"))
    return forebay.Pipeline(p, forebay.Image(), *sources).transform(forebay.Resize(resize))


def to(p: forebay.Pipeline, device: str | None, **kw: Any) -> Any:
    if device is not None:
        pytest.importorskip("torch")
        return p.to_torch(device, **kw)
    return p.to_numpy(**kw)


def host(x: Any) -> np.ndarray:
    return np.asarray(x.cpu() if hasattr(x, "cpu") else x)


def numbers(batch: Any) -> np.ndarray:
    """The rows of a batch, from its pixels."""
    return np.rint(host(batch["image"])[:, :, 0].mean((-2, -1)) / 4).astype(int)


@pytest.mark.parametrize("device", DEVICES)
def test_a_sample_is_different_rows_of_one_scene_in_every_source(
    ds: str, device: str | None
) -> None:
    p = plan(ds)
    counts = {b["pose"].shape[1] for _, (_, b) in zip(range(12), to(pipe(p), device).steps())}
    assert counts == {2, 3, 4, 5}
    scenes: Counter[int] = Counter()
    for step, b in to(pipe(p), device).epoch(0):
        got = numbers(b)
        samples, count = got.shape
        assert samples == min(4, 12 // count)
        assert b["image"].shape == (samples, count, 3, 32, 32)
        assert np.array_equal(host(b["number"]), got)
        assert np.array_equal(
            host(b["pose"]), np.broadcast_to(got[..., None, None], (*got.shape, 2, 3))
        )
        of = SCENE_OF[got]
        assert (of == of[:, :1]).all()
        for row, scene in zip(got, of[:, 0]):
            # (a scene of fewer rows than the step takes repeats them)
            assert len(set(row)) == min(count, SCENES[scene])
        assert host(b["row"]).shape == host(b["epoch"]).shape == got.shape
        scenes.update(of[host(b["epoch"])[:, 0] == 0][:, 0].tolist())
    assert step + 1 == p.steps(0) and p.samples(0) == len(SCENES)
    assert scenes == Counter(range(len(SCENES)))


@pytest.mark.parametrize("device", DEVICES)
def test_the_view_a_resume_and_one_step_match_the_run(ds: str, device: str | None) -> None:
    p = to(pipe(plan(ds)), device)
    it = iter(p.steps())
    ran = [next(it)[1] for _ in range(5)]
    state = p.state_dict()
    rest = [next(it)[1] for _ in range(3)]
    it.close()
    q = to(pipe(plan(ds)), device)
    q.load_state_dict(state)
    again = [b for _, (_, b) in zip(range(3), q.steps())]
    for a, b in zip(rest, again):
        assert np.array_equal(host(a["row"]), host(b["row"]))
        assert np.array_equal(host(a["image"]), host(b["image"]))
    view = plan(ds).view(steps=8)
    rows = np.concatenate([host(b["row"]).ravel() for b in (*ran, *rest)])
    assert np.array_equal(view.samples["row"], rows)
    assert view.steps["samples"].tolist() == [len(b["row"]) for b in (*ran, *rest)]
    assert (view.samples["bytes"] > 0).all()
    assert np.array_equal(host(p.batch_at(3)["image"]), host(ran[3]["image"]))
    at = int(host(ran[4]["position"])[1, 1])
    assert np.array_equal(host(p.item_at(at)["row"]), host(ran[4]["row"])[1])


def test_ranks_share_the_count_and_split_the_scenes(ds: str) -> None:
    ranks = [
        [b for _, b in pipe(plan(ds, world_size=2, rank=r, max_rows=8)).to_numpy().epoch(0)]
        for r in (0, 1)
    ]
    assert len(ranks[0]) == len(ranks[1])
    seen = Counter()
    for a, b in zip(*ranks):
        assert a["row"].shape == b["row"].shape
        for x in (a, b):
            seen.update(SCENE_OF[numbers(x)][x["epoch"][:, 0] == 0][:, 0].tolist())
    assert seen == Counter(range(len(SCENES)))


@pytest.mark.parametrize("last", [forebay.Last.PARTIAL, forebay.Last.DROP])
def test_epoch_ends(ds: str, last: forebay.Last) -> None:
    p = plan(ds, last=last)
    for e in range(3):
        got = [len(b["row"]) for _, b in pipe(p).to_numpy().epoch(e)]
        assert sum(got) == p.samples(e) and len(got) == p.steps(e)
    assert p.samples(0) == len(SCENES) if last is forebay.Last.PARTIAL else p.samples(0) <= 10


def test_another_epoch_draws_other_rows(ds: str) -> None:
    p = pipe(plan(ds, count=3, max_rows=None))
    drawn = [
        {tuple(sorted(r)) for _, b in p.to_numpy().epoch(e) for r in numbers(b)} for e in (0, 1)
    ]
    assert len(drawn[0] - drawn[1]) > 5


@pytest.mark.parametrize("device", DEVICES)
def test_an_unreadable_image_is_replaced_from_its_own_scene(
    tmp_path: Any, device: str | None
) -> None:
    # (one image of scene 2, and the whole of scene 0)
    bad = (9, 0, 1, 2)
    ds = write(tmp_path, bad)
    failures = 0
    for _, b in to(pipe(plan(ds)), device).epoch(0):
        got = numbers(b)
        assert not np.isin(got, bad).any()
        assert np.array_equal(host(b["number"]), got)
        assert np.array_equal(host(b["pose"])[..., 0, 0], got)
        of = SCENE_OF[got]
        assert (of == of[:, :1]).all()
        failures += b["failures"]
    assert failures >= 3


@pytest.mark.parametrize("device", DEVICES)
def test_random_size_gives_each_step_one_size(ds: str, device: str | None) -> None:
    p = plan(ds, batching=forebay.RandomSize(SIZES))
    seen = Counter()
    for _, (_, b) in zip(range(20), to(pipe(p, resize=None), device).steps()):
        assert tuple(b["image"].shape[-2:]) == SIZES[b["bucket"]]
        seen[b["bucket"]] += 1
    assert set(seen) == {0, 1, 2}


@pytest.mark.parametrize("device", DEVICES)
def test_random_size_of_plain_rows(ds: str, device: str | None) -> None:
    p = forebay.Plan(
        forebay.Dataset(ds), global_batch_size=8, seed=0, batching=forebay.RandomSize(SIZES)
    )
    rows, sizes = Counter(), set()
    for _, b in to(pipe(p, POSE, resize=None), device).epoch(0):
        assert len(b["row"]) == 8
        got = np.rint(host(b["image"])[:, 0].mean((-2, -1)) / 4)
        assert np.array_equal(host(b["pose"])[:, 0, 0], got)
        rows.update(host(b["row"])[host(b["epoch"]) == 0].tolist())
        sizes.add(tuple(b["image"].shape[-2:]))
    assert rows == Counter(range(len(SCENE_OF))) and len(sizes) > 1


@pytest.mark.parametrize("device", DEVICES)
def test_stages_run_on_rows_and_functions_on_samples(ds: str, device: str | None) -> None:
    pytest.importorskip("torch")
    seen = []

    def look(batch: Any) -> Any:
        seen.append(tuple(batch["image"].shape))
        return batch

    norm = forebay.Normalize((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    p = forebay.Pipeline(plan(ds), forebay.Image(), POSE)
    p = p.transform(forebay.Resize((32, 32)), norm).map(look)
    for _, (_, b) in zip(range(4), p.to_torch(device or "cpu").steps()):
        assert b["image"].is_floating_point() and b["image"].ndim == 5
        got = np.rint(host(b["image"])[:, :, 0].mean((-2, -1)) * 255 / 4)
        assert np.array_equal(host(b["pose"])[..., 0, 0], got)
    assert all(len(s) == 5 for s in seen)


def test_where_keeps_rows(ds: str) -> None:
    p = plan(ds, where="number >= 20", count=2, max_rows=None)
    kept = np.unique(SCENE_OF[20:])
    assert p.samples(0) == len(kept)
    for _, b in pipe(p).to_numpy().epoch(0):
        assert (numbers(b) >= 20).all()


@pytest.mark.parametrize("device", DEVICES)
def test_with_replacement_a_sample_can_repeat_a_row(ds: str, device: str | None) -> None:
    units = forebay.RandomRows("scene", count=4, replacement=True)
    repeats = samples = 0
    for _, (_, b) in zip(range(40), to(pipe(plan(ds, units=units)), device).steps()):
        got = numbers(b)
        assert np.array_equal(host(b["number"]), got) and np.array_equal(
            host(b["pose"])[..., 0, 0], got
        )
        assert (SCENE_OF[got] == SCENE_OF[got[:, :1]]).all()
        repeats += sum(len(set(row)) < 4 for row in got.tolist())
        samples += len(got)
    # (four draws from each scene: all different with probability (1 - 1/n)(1 - 2/n)(1 - 3/n))
    n = np.array(SCENES)
    want = 1 - np.mean((1 - 1 / n) * (1 - 2 / n) * (1 - 3 / n))
    assert abs(repeats / samples - want) < 0.12


def test_messages(ds: str) -> None:
    with pytest.raises(ValueError, match="from 1"):
        forebay.RandomRows("scene", count=(3, 2))
    with pytest.raises(ValueError, match="can have 5 rows"):
        forebay.RandomRows("scene", count=(2, 5), max_rows=4)
    with pytest.raises(ValueError, match="does not take weights="):
        plan(ds, weights=np.ones(len(SCENE_OF)))
    with pytest.raises(ValueError, match="unknown attribute 'scenes'"):
        plan(ds, units=forebay.RandomRows("scenes", count=2)).samples(0)
    with pytest.raises(ValueError, match="reads forebay.Image, forebay.Tensor of one shape"):
        forebay.Pipeline(plan(ds), forebay.Fields("number"))
    state = pipe(plan(ds)).to_numpy()
    next(iter(state.steps()))
    saved = state.state_dict()
    two = pipe(plan(ds, world_size=2, rank=0)).to_numpy()
    with pytest.raises(ValueError, match="limits each rank's rows"):
        two.load_state_dict(saved)


def grey(images: Any) -> np.ndarray:
    """Which images of `[B, N, 3, H, W]` have three equal channels."""
    x = host(images)
    return (np.abs(x - x[:, :, :1]) < 1e-3).all((2, 3, 4))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("same", [0.0, 0.5, 1.0])
def test_colour_choices_of_a_sample(ds: str, device: str | None, same: float) -> None:
    jitter = forebay.ColorJitter(0.5, same_in_sample=same)
    p = pipe(plan(ds, count=4, max_rows=None)).transform(
        jitter, forebay.RandomGrayscale(0.5, same_in_sample=same)
    )
    shared = total = 0
    for _, (_, b) in zip(range(12), to(p, device).steps()):
        # (every image is one colour: blue, 128 at brightness 1, gives the drawn factor)
        g, blue = grey(b["image"]), host(b["image"])[:, :, 2, 0, 0]
        for flags, v in zip(g, blue):
            total += 1
            if flags.all() or not flags.any():
                shared += flags.all() or bool(np.ptp(v) < 1e-3)
    assert {0.0: shared < 0.3 * total, 0.5: 0.2 < shared / total < 0.85, 1.0: shared == total}[same]


@pytest.mark.skipif(not GPU, reason="needs a GPU")
def test_the_cpu_and_the_gpu_choose_the_same_colours(ds: str) -> None:
    ops = (
        forebay.ColorJitter(0.5, 0.5, 0.5, 0.1, same_in_sample=0.5),
        forebay.RandomGrayscale(0.3),
    )
    p = pipe(plan(ds)).transform(*ops)
    for _, (_, a), (_, b) in zip(range(6), to(p, "cpu").steps(), to(p, "cuda:0").steps()):
        assert np.allclose(host(a["image"]), host(b["image"]), atol=2e-3)


def test_same_in_sample_needs_random_rows(ds: str) -> None:
    p = forebay.Plan(forebay.Dataset(ds), global_batch_size=4, seed=1)
    with pytest.raises(ValueError, match="RandomRows"):
        pipe(p).transform(forebay.ColorJitter(0.5, same_in_sample=0.5)).to_numpy()


@pytest.mark.parametrize("device", DEVICES)
def test_a_primed_dataset_keeps_images_depth_and_cameras_together(
    tmp_path: Any, device: str | None
) -> None:
    rng = np.random.default_rng(0)
    file = forebay.index.File()
    table: dict[str, list[Any]] = {c: [] for c in ("image", "depth", "K", "scene", "cx", "cy")}
    y, x = np.mgrid[:96, :128]
    for i in range(24):
        name = str(tmp_path / f"{i}")
        Image.fromarray(np.stack([x, 2 * y, 0 * x + 9 * i], -1).astype(np.uint8)).save(
            f"{name}.png"
        )
        Image.fromarray((1000 * i + 128 * y + x).astype(np.uint16)).save(f"{name}-depth.png")
        cx, cy = rng.uniform(50, 78), rng.uniform(40, 56)
        np.array([[90, 0, cx], [0, 90, cy], [0, 0, 1]], np.float32).tofile(f"{name}.bin")
        row = (f"{name}.png", f"{name}-depth.png", f"{name}.bin", f"s{i % 4}", cx, cy)
        for c, v in zip(table, row):
            table[c].append(v)
    files = {c: file for c in ("image", "depth", "K")}
    forebay.index.table(str(tmp_path / "ds"), table, file_columns=files)
    camera = dict(dtype=forebay.DType.FLOAT32, shape=(3, 3), role=forebay.Role.INTRINSICS)
    p = forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset(str(tmp_path / "ds")),
            global_batch_size=3,
            units=forebay.RandomRows("scene", count=(2, 4), max_rows=8),
            batching=forebay.RandomSize([(48, 64), (64, 48)]),
        ),
        forebay.Image(),
        forebay.Image("depth", role=forebay.Role.DEPTH, belongs_to="image"),
        forebay.Tensor("K", belongs_to="image", **camera),
    ).transform(
        forebay.RandomResizedCrop(None, scale=(0.6, 1.0), ratio=None, at=forebay.Point("cx", "cy"))
    )
    q = forebay.priming.prime_for(p, str(tmp_path / "primed"), codec=forebay.Codec.PNG).pipeline
    # A pixel's colours, its depth and the camera all say where in which image it is.
    sizes = set()
    for _, (_, b) in zip(range(8), to(q, device, max_failures=0).steps()):
        image, depth, k = (host(b[c]).astype(float) for c in ("image", "depth", "K"))
        out = image.shape[-2:]
        sizes.add(out)
        image, depth, k = image.reshape(-1, 3, *out), depth.reshape(-1, *out), k.reshape(-1, 3, 3)
        i = np.rint(image[:, 2].mean((-2, -1)) / 9)
        scene = i.reshape(host(b["image"]).shape[:2]) % 4
        assert (scene == scene[:, :1]).all()
        place = depth - 1000 * i[:, None, None]
        sy, sx = np.divmod(np.rint(place), 128)
        assert np.abs(sx - image[:, 0]).max() <= 2 and np.abs(2 * sy - image[:, 1]).max() <= 4
        py, px = np.mgrid[: out[0], : out[1]]
        c = np.array([(table["cx"][int(j)], table["cy"][int(j)]) for j in i])
        for got, pixel, at in ((sx, px, 0), (sy, py, 1)):
            f, o = k[:, at, at, None, None], k[:, at, 2, None, None]
            assert np.abs((pixel - o) / f * 90 + c[:, at, None, None] - got).max() <= 1
    assert sizes == {(48, 64), (64, 48)}
