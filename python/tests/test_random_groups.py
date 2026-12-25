"""Several images of one column: one read and decode, each with its own crops and random group."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay.keys import ImageKey, meta_of

torch = pytest.importorskip("torch")

GPU = os.environ.get("FOREBAY_GPU_TESTS") == "1"
DEVICES = ["cpu", *(["cuda:0"] if GPU else [])]
N = 16


def _photo(i: int) -> np.ndarray:
    """A smooth photo, whose content differs everywhere."""
    h, w = 90 + 4 * i, 130 - 3 * i
    y, x = np.mgrid[:h, :w].astype(np.float64)
    waves = [np.sin(x / (9 + c) + i) + np.cos(y / (7 + c) - c) for c in range(3)]
    return (127 + 60 * np.stack(waves, -1)).clip(0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, forebay.Dataset]:
    """The photos as PNG and as JPEG, each with a mask PNG and two points (pixel indices)."""
    d: Path = tmp_path_factory.mktemp("groups")
    out = {}
    for kind, opts in (("png", {}), ("jpg", {"quality": 95, "subsampling": 0})):
        rows: dict[str, list[str]] = {"image": [], "mask": [], "pts": []}
        for i in range(N):
            a = _photo(i)
            Image.fromarray(a).save(d / f"{i}.{kind}", **opts)
            Image.fromarray((a[..., 0] > 127).astype(np.uint8)).save(d / f"{i}-m.png")
            (d / f"{i}.pts").write_bytes(np.array([[20, 30], [60, 50]], np.float32).tobytes())
            for c, f in (("image", f"{i}.{kind}"), ("mask", f"{i}-m.png"), ("pts", f"{i}.pts")):
                rows[c].append(str(d / f))
        files = {c: forebay.index.File() for c in rows}
        forebay.index.table(
            str(d / kind), {**rows, "label": list(range(N)), "one": [0] * N}, file_columns=files
        )
        out[kind] = forebay.Dataset(str(d / kind))
    return out


CROPS = {
    "big": (forebay.RandomResizedCrop(48, scale=(0.3, 1.0)), forebay.HFlip()),
    "small": (forebay.RandomResizedCrop((20, 28), scale=(0.05, 0.3)), forebay.HFlip()),
    "whole": (forebay.Resize((32, 40), interpolation=forebay.Interpolation.BICUBIC),),
    "centre": (forebay.Resize(40), forebay.CenterCrop(32)),
}


def _plan(ds: forebay.Dataset, batch: int = 8, **kw: Any) -> forebay.Plan:
    return forebay.Plan(ds, global_batch_size=batch, seed=3, **kw)


def _batches(
    p: forebay.Pipeline, device: str, n: int = 2, **kw: Any
) -> list[dict[str, np.ndarray]]:
    out = []
    p = p.to_torch(device, **kw)
    for _, b in p.epoch(0):
        out.append({k: v.cpu().numpy() if hasattr(v, "cpu") else v for k, v in b.items()})
        if len(out) == n:
            break
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("resize_on", [forebay.On.AUTO, forebay.On.CPU])
@pytest.mark.parametrize("kind", ["png", "jpg"])
def test_each_image_is_what_its_own_pipeline_makes(
    data: dict[str, forebay.Dataset], kind: str, device: str, resize_on: forebay.On
) -> None:
    plan = _plan(data[kind])
    images = [
        forebay.Image(name=n, resize_on=resize_on, random_group=g)
        for n, g in zip(CROPS, (None, "b", "c", None))
    ]
    p = forebay.Pipeline(plan, *images, forebay.Fields("label"))
    for n, ops in CROPS.items():
        p = p.transform(*ops, columns=[n])
    got = _batches(p, device)
    for i, im in enumerate(images):
        alone = _batches(forebay.Pipeline(plan, im).transform(*CROPS[im.key]), device)
        for a, b in zip(got, alone, strict=True):
            assert np.array_equal(a["label"], a["row"])
            assert np.array_equal(a["row"], b["row"])
            x, y = a[im.key].astype(int), b[im.key].astype(int)
            assert x.shape == y.shape == (8, 3, *y.shape[2:])
            # (a JPEG shrinks as it decodes by what its largest output needs)
            assert abs(x - y).max() <= (0 if kind == "png" else 14)
            assert abs(x - y).mean() <= (0 if kind == "png" else 0.8)
            for key in (ImageKey.CROP, ImageKey.FLIP):
                mine = key.value if i == 0 else meta_of(im.key, key)
                assert np.array_equal(a[mine], b[key.value])


@pytest.mark.parametrize("device", DEVICES)
def test_a_group_shares_its_choices_and_others_draw_apart(
    data: dict[str, forebay.Dataset], device: str
) -> None:
    ops = (
        forebay.RandomResizedCrop(32),
        forebay.HFlip(),
        forebay.ColorJitter(0.4, 0.4, 0.4, 0.1),
        forebay.RandomGrayscale(0.3),
        forebay.Normalize(),
    )
    groups = {"a": None, "b": None, "c": "x", "d": "x", "e": "y"}
    images = [forebay.Image(name=n, random_group=g) for n, g in groups.items()]
    p = forebay.Pipeline(_plan(data["png"]), *images).transform(*ops, columns=list(groups))
    for b in _batches(p, device):
        same = {(m, n): np.array_equal(b[m], b[n]) for m in groups for n in groups}
        assert all(eq == (groups[m] == groups[n]) for (m, n), eq in same.items())


def test_the_cpu_and_the_gpu_draw_alike(data: dict[str, forebay.Dataset]) -> None:
    if not GPU:
        pytest.skip("needs FOREBAY_GPU_TESTS=1")
    p = forebay.Pipeline(
        _plan(data["png"]), forebay.Image(name="a"), forebay.Image(name="b", random_group="b")
    )
    for n in "ab":
        p = p.transform(
            forebay.RandomResizedCrop(32),
            forebay.HFlip(),
            forebay.ColorJitter(0.4, 0.4, 0.2, 0.1),
            forebay.Normalize(),
            columns=[n],
        )
    for c, g in zip(_batches(p, "cpu"), _batches(p, "cuda:0"), strict=True):
        for n in "ab":
            assert abs(c[n] - g[n]).max() < 0.06
            assert abs(c[n] - g[n]).mean() < 0.006


@pytest.mark.parametrize("device", DEVICES)
def test_targets_follow_the_image_they_belong_to(
    data: dict[str, forebay.Dataset], device: str
) -> None:
    ds = data["png"]

    def sources(n: str, group: str | None) -> list[Any]:
        mask = forebay.Image("mask", name=f"{n}_m", role=forebay.Role.MASK, belongs_to=n)
        return [forebay.Image(name=n, random_group=group), mask]

    def points(n: str) -> forebay.Tensor:
        role = forebay.Role.POINTS_INDEX
        return forebay.Tensor(
            "pts", dtype=forebay.DType.FLOAT32, shape=(2, 2), role=role, belongs_to=n
        )

    def chain(p: forebay.Pipeline, n: str, side: int) -> forebay.Pipeline:
        crop = forebay.RandomResizedCrop(side, scale=(0.3, 1.0))
        p = p.transform(crop, forebay.HFlip(), columns=[n])
        return p.transform(forebay.RandomAffine(degrees=20), columns=[n])

    both = forebay.Pipeline(_plan(ds), *sources("a", None), *sources("b", "b"), points("b"))
    both = chain(chain(both, "a", 48), "b", 32)
    alone = {
        "a": chain(forebay.Pipeline(_plan(ds), *sources("a", None)), "a", 48),
        "b": chain(forebay.Pipeline(_plan(ds), *sources("b", "b"), points("b")), "b", 32),
    }
    got = _batches(both, device)
    for n, p in alone.items():
        for x, y in zip(got, _batches(p, device), strict=True):
            for k in (n, f"{n}_m", *(["pts"] if n == "b" else [])):
                assert np.array_equal(x[k], y[k]), k
            lit = x[n][:, 0] > 127
            assert (lit == (x[f"{n}_m"][:, 0] == 1)).mean() > 0.9
    assert not np.array_equal(got[0][meta_of("b", ImageKey.CROP)], got[0]["crop"])


@pytest.mark.parametrize("device", DEVICES)
def test_a_damaged_image_is_replaced_in_every_output(
    data: dict[str, forebay.Dataset], device: str, tmp_path: Path
) -> None:
    files = []
    for i in range(N):
        files.append(str(tmp_path / f"{i}.png"))
        Image.fromarray(np.full((40, 40, 3), 10 * i + 5, np.uint8)).save(files[-1])
    ds_dir = str(tmp_path / "ds")
    forebay.index.table(ds_dir, {"image": files}, file_columns={"image": forebay.index.File()})
    raw = Path(files[3]).read_bytes()
    Path(files[3]).write_bytes(raw[:40] + bytes(len(raw) - 40))
    images = [forebay.Image(name="a"), forebay.Image(name="b", random_group="b")]
    for policy in (forebay.OnFailure.REPLACE, forebay.OnFailure.ZERO):
        p = forebay.Pipeline(_plan(forebay.Dataset(ds_dir)), *images)
        p = p.transform(forebay.Resize((16, 16)), columns=["a"])
        p = p.transform(forebay.RandomResizedCrop(24), columns=["b"])
        seen = 0
        for b in _batches(p, device, on_failure=policy):
            for s, row in enumerate(b["row"]):
                level = {int(v) for n in "ab" for v in np.unique(b[n][s])}
                bad = policy is forebay.OnFailure.ZERO and row == 3
                seen += bad
                assert level == {0 if bad else 10 * int(row) + 5}
        assert seen == (policy is forebay.OnFailure.ZERO)


@pytest.mark.parametrize("device", DEVICES)
def test_a_partial_batch_and_a_resumed_loop(data: dict[str, forebay.Dataset], device: str) -> None:
    plan = _plan(data["jpg"], 6, last=forebay.Last.PARTIAL, shuffle=forebay.Shuffle.NONE)
    p = forebay.Pipeline(plan, forebay.Image(name="a"), forebay.Image(name="b", random_group="b"))
    p = p.transform(forebay.RandomResizedCrop(32), columns=["a"])
    p = p.transform(forebay.RandomResizedCrop(16), forebay.Normalize(), columns=["b"])
    whole = _batches(p, device, 3)
    assert [len(b["a"]) for b in whole] == [len(b["b"]) for b in whole] == [6, 6, 4]
    run = p.to_torch(device)
    it = iter(run.epoch(0))
    next(it)
    state = run.state_dict()
    again = p.to_torch(device)
    again.load_state_dict(state)
    _, b = next(again.steps())
    for n in "ab":
        assert np.array_equal(b[n].cpu().numpy(), whole[1][n])


@pytest.mark.parametrize("device", DEVICES)
def test_a_clip_of_images_draws_from_its_group(
    data: dict[str, forebay.Dataset], device: str
) -> None:
    """A clip's frames share one flip and one set of colours, drawn from the image's group."""
    from forebay.augment import reference
    from forebay.random import salted
    from forebay.sources import draw_salt

    plan = _plan(data["png"], 2, units=forebay.Clips(frames=4, group="one"))
    ops = (forebay.HFlip(), forebay.ColorJitter(0.4), forebay.Normalize((0.5,) * 3, (0.5,) * 3))

    def made(group: str | None, *ops: Any) -> dict[str, np.ndarray]:
        p = forebay.Pipeline(plan, forebay.Image(random_group=group))
        return _batches(p.transform(forebay.Resize((48, 40)), *ops), device, 1)[0]

    sized = made(None)
    x = torch.from_numpy(sized["image"]).reshape(8, 3, 48, 40)
    outputs = []
    for group in (None, "a", "b"):
        got = made(group, *ops)
        assert np.array_equal(got["draw"], sized["draw"])
        want = reference(x, ops, salted(sized["draw"], draw_salt(group)), frames=4).numpy()
        assert np.abs(got["image"].reshape(want.shape) - want).max() < 0.02
        outputs.append(want)
    assert not np.array_equal(outputs[0], outputs[1])
    assert not np.array_equal(outputs[1], outputs[2])


def test_images_of_one_column_must_decode_alike(data: dict[str, forebay.Dataset]) -> None:
    plan = _plan(data["png"])
    a = forebay.Image(name="a")
    for other, message in (
        (forebay.Image(name="b", dct_scaling=False), "dct_scaling= differs"),
        (forebay.Image(name="b", role=forebay.Role.MASK, belongs_to="a"), "as an image and as a"),
        (forebay.Image(name="a"), "both deliver batch key 'a'"),
        (forebay.Image(name="label"), "is also the column"),
    ):
        fields = (
            forebay.Fields("label", name="y") if other.key == "label" else forebay.Fields("label")
        )
        with pytest.raises(ValueError, match=message):
            forebay.Pipeline(plan, a, other, fields)
    jpeg = [forebay.Image(name=n, jpeg=forebay.On.GPU) for n in "ab"]
    with pytest.raises(ValueError, match="read it with one Image"):
        forebay.Pipeline(plan, *jpeg)
    p = forebay.Pipeline(plan, a, forebay.Image(name="b"))
    with pytest.raises(ValueError, match="each needs one size"):
        p.transform(
            forebay.ResizeShortestEdge(32, max_size=64), forebay.Pad(multiple_of=32), columns=["a"]
        )
    with pytest.raises(ValueError, match="not empty"):
        forebay.Image(random_group="")
    mask = forebay.Image("mask", role=forebay.Role.MASK, belongs_to="a", random_group="z")
    with pytest.raises(ValueError, match="uses its image's random group"):
        forebay.Pipeline(plan, a, mask)
