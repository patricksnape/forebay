"""Priming that resizes an image takes the same sources as training (`forebay.prime(sources=)`):
every declared follower of the image is resized with it exactly once, in the image's frame, the
frame and the size are recorded, and an ambiguous resize raises. A plan on the primed copy then maps
every sample's address (`source_rows`) and targets back to the source exactly, and priming the
primed copy again transforms nothing a second time."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import _declare
from forebay.kinds import Kind, set_kinds

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

ROWS, SHORT = 12, 16


def _sizes(r: int) -> tuple[int, int]:
    """Row r's image (width, height)."""
    return 40 + 3 * r, 30 + 2 * (r % 5)


def _points(r: int) -> np.ndarray:
    w, h = _sizes(r)
    return np.asarray([[0.5, 0.5], [w / 3 + r, h / 2], [w - 0.25, h - 1.75]], np.float32)


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> str:
    """12 rows: a noise image, a mask of 4 classes in 8-pixel tiles and three points, of various
    sizes."""
    d = tmp_path_factory.mktemp("prime-followers")
    table: dict[str, list[str]] = {"image": [], "mask": [], "points": []}
    for r in range(ROWS):
        w, h = _sizes(r)
        rgb = np.random.default_rng(r).integers(0, 256, (h, w, 3), dtype=np.uint8)
        y, x = np.mgrid[:h, :w]
        Image.fromarray(rgb).save(d / f"{r}.png")
        Image.fromarray(((x // 8 + y // 8 + r) % 4).astype(np.uint8)).save(d / f"{r}-mask.png")
        (d / f"{r}.pts").write_bytes(_points(r).tobytes())
        for c, p in (("image", f"{r}.png"), ("mask", f"{r}-mask.png"), ("points", f"{r}.pts")):
            table[c].append(str(d / p))
    forebay.index.table(str(d / "ds"), table, file_columns={c: forebay.index.File() for c in table})
    ds = forebay.Dataset(str(d / "ds"))
    set_kinds(ds, {"points": Kind(forebay.Codec.RAW, forebay.DType.FLOAT32, (None, 2))})
    return str(d / "ds")


SOURCES = (
    forebay.Image("image"),
    forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image"),
    forebay.Tensor("points", role=forebay.Role.POINTS, belongs_to="image"),
)
RESIZE = {"image": forebay.writer.Image(forebay.Codec.PNG, short_side=SHORT)}


def _prime(src: str, out: Path, **kw: Any) -> forebay.Dataset:
    forebay.prime(
        forebay.Dataset(src),
        str(out),
        **({"order": list(range(ROWS))[::-1], "transcode": RESIZE, "sources": SOURCES} | kw),
    )
    return forebay.Dataset(str(out))


def _delivered(ds: forebay.Dataset) -> list[tuple[int, dict[str, bytes]]]:
    """Every sample of a plan's first epoch over `ds`, read as stored: (row, {column: bytes})."""
    pipe = forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=4, seed=0), forebay.Bytes("image", "mask", "points")
    )
    out = []
    for _, b in pipe.to_numpy().epoch(0):
        for i, row in enumerate(np.asarray(b["row"]).tolist()):
            out.append((int(row), {c: bytes(b[c][i]) for c in ("image", "mask", "points")}))
    return out


def _pixels(b: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(b)))


def _target(w: int, h: int) -> tuple[int, int]:
    """The (width, height) a short side of SHORT gives (no upscaling), as priming rounds."""
    s = min(1.0, SHORT / min(w, h))
    return (w, h) if s >= 1.0 else (max(1, round(w * s)), max(1, round(h * s)))


def _check_round_trip(primed: forebay.Dataset, src: str) -> None:
    rows = forebay.source_rows(primed)
    a = forebay.attributes(primed)
    frame = forebay.priming._provenance(primed)["image"]
    assert frame.followers == ("mask", "points")
    assert not any(c.endswith(("_frame_width", "_frame_height")) for c in a.keys()), (
        "the frame is not a row column"
    )
    got = _delivered(primed)
    assert sorted(r for r, _ in got) == list(range(ROWS))
    for row, blobs in got:
        s = int(rows[row])
        w, h = _sizes(s)
        tw, th = _target(w, h)
        image, mask = _pixels(blobs["image"]), _pixels(blobs["mask"])
        assert image.shape == (th, tw, 3) and mask.shape == (th, tw), (row, s)
        # The image's recorded size.
        assert (int(a["width"][row]), int(a["height"][row])) == (
            tw,
            th,
        )
        assert (int(frame.width[row]), int(frame.height[row])) == (w, h)
        # The mask: the source mask resampled (nearest) once, to the image's size.
        ref, _, _ = forebay._forebay.transcode_image(
            (Path(src).parent / f"{s}-mask.png").read_bytes(), True, (tw, th), "png"
        )
        np.testing.assert_array_equal(mask, _pixels(ref))
        assert set(np.unique(mask)) <= {0, 1, 2, 3}
        # The points: scaled once into the stored frame, and back by the recorded frame.
        pts = np.frombuffer(blobs["points"], np.float32).reshape(-1, 2)
        scale = np.asarray([tw / w, th / h])
        np.testing.assert_array_equal(
            pts, (_points(s).astype(np.float64) * scale).astype(np.float32)
        )
        back = pts.astype(np.float64) * np.asarray(
            [frame.width[row] / a["width"][row], frame.height[row] / a["height"][row]]
        )
        np.testing.assert_allclose(back, _points(s), rtol=0, atol=1e-4)


def test_a_resize_reaches_every_follower_once_and_maps_back(source: str, tmp_path: Path) -> None:
    primed = _prime(source, tmp_path / "primed")
    assert forebay.kinds.kinds(primed)["mask"].codec is forebay.Codec.PNG
    _check_round_trip(primed, source)


def test_priming_the_primed_copy_transforms_nothing_twice(source: str, tmp_path: Path) -> None:
    """The same declarations and resize on the primed copy change no pixel and no coordinate, keep
    the frame of the first source, and its rows still map back to the first source."""
    once = _prime(source, tmp_path / "once")
    twice = _prime(once.dataset_dir, tmp_path / "twice", order=list(range(ROWS)))
    _check_round_trip(twice, source)
    by_source = {int(forebay.source_rows(once)[r]): b for r, b in _delivered(once)}
    for r, b in _delivered(twice):
        first = by_source[int(forebay.source_rows(twice)[r])]
        np.testing.assert_array_equal(_pixels(b["image"]), _pixels(first["image"]))
        np.testing.assert_array_equal(_pixels(b["mask"]), _pixels(first["mask"]))
        assert b["points"] == first["points"]


def test_an_ambiguous_resize_raises(source: str, tmp_path: Path) -> None:
    mask = forebay.writer.Image(forebay.Codec.PNG, short_side=SHORT)
    with pytest.raises(ValueError, match="give it no transcode of its own"):
        _prime(source, tmp_path / "a", transcode=RESIZE | {"mask": mask})
    with pytest.raises(ValueError, match="'mask', not declared"):
        _prime(source, tmp_path / "b", transcode=RESIZE | {"mask": mask}, sources=SOURCES[:1])
    with pytest.raises(ValueError, match="not declared an image"):
        _prime(source, tmp_path / "c", sources=SOURCES[1:])
    with pytest.raises(ValueError, match="give belongs_to="):
        forebay.Tensor("mask", role=forebay.Role.MASK)
    with pytest.raises(ValueError, match="an image belongs to nothing"):
        forebay.Image("image", belongs_to="mask")


def test_plain_repacking_needs_no_roles_and_training_reads_the_same_declarations(
    source: str, tmp_path: Path
) -> None:
    """Without a resize, priming copies every column as is, declarations or none; the declarations
    give a training pipeline its targets."""
    forebay.prime(forebay.Dataset(source), str(tmp_path / "plain"))
    plain = forebay.Dataset(str(tmp_path / "plain"))
    for row, blobs in _delivered(plain):
        s = int(forebay.source_rows(plain)[row])
        assert blobs["points"] == (Path(source).parent / f"{s}.pts").read_bytes()
    assert _declare.targets(forebay.sources.declared(SOURCES, by_key=True)) == {
        "mask": forebay.Role.MASK,
        "points": forebay.Role.POINTS,
    }


def test_a_plain_repack_keeps_the_frames_of_the_first_source(source: str, tmp_path: Path) -> None:
    """A prime of the primed copy that resizes nothing keeps the dataset's provenance, row by row in
    its new order: every follower still maps back to the first source."""
    once = _prime(source, tmp_path / "once")
    again = _prime(
        once.dataset_dir,
        tmp_path / "again",
        order=list(range(ROWS))[3:] + [0, 1, 2],
        transcode={},
        sources=(),
    )
    _check_round_trip(again, source)


@pytest.mark.parametrize("op", [forebay.Resize((48, 48)), forebay.RandomResizedCrop((48, 48))])
@pytest.mark.parametrize("points", ["float32", "unknown", "none"])
def test_prime_for_moves_followers_with_their_image(tmp_path: Path, op: Any, points: str) -> None:
    """A pixel's colour is its place in the source, so points and masks show where they landed."""
    w, h, at = 800, 600, [(400.0, 300.0), (240.0, 200.0), (560.0, 380.0)]
    y, x = np.mgrid[:h, :w]
    table: dict[str, list[Any]] = {c: [] for c in ("image", "mask", "points")}
    for i in range(12):
        name = str(tmp_path / str(i))
        Image.fromarray(np.stack([x / 4, y / 4, 0 * x], -1).astype(np.uint8)).save(f"{name}.png")
        Image.fromarray((x // 100 + 8 * (y // 100)).astype(np.uint8)).save(f"{name}-m.png")
        np.array(at, np.float32).tofile(f"{name}.bin")
        for c, end in zip(table, (".png", "-m.png", ".bin")):
            table[c].append(name + end)
    file = forebay.index.File()
    forebay.index.table(str(tmp_path / "ds"), table, file_columns={c: file for c in table})
    ds = forebay.Dataset(str(tmp_path / "ds"))
    if points == "float32":
        set_kinds(ds, {"points": Kind(forebay.Codec.RAW, forebay.DType.FLOAT32, (None, 2))})
    sources: list[Any] = [
        forebay.Image(),
        forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image"),
    ]
    if points != "none":
        sources.append(
            forebay.Tensor(
                "points",
                dtype=forebay.DType.FLOAT32,
                shape=(3, 2),
                role=forebay.Role.POINTS,
                belongs_to="image",
            )
        )
    p = forebay.Pipeline(forebay.Plan(ds, global_batch_size=12), *sources).transform(op)
    rep = forebay.priming.prime_for(p, str(tmp_path / "primed"), codec=forebay.Codec.PNG)
    assert rep.pipeline is not None
    # The images are stored smaller, unless a follower cannot be resized with them.
    stored = forebay.attributes(rep.pipeline.plan.dataset)["width"]
    assert (np.asarray(stored) < w).all() == (points != "unknown")
    b = next(iter(rep.pipeline.to_numpy(max_failures=0).epoch(0)))[1]
    image, mask = b["image"].astype(float) * 4, np.asarray(b["mask"]).reshape(12, 48, 48)
    # (away from the edges of the mask's squares, where the image's resize blends)
    sx, sy = image[:, 0], image[:, 1]
    inner = (np.abs(sx % 100 - 50) < 25) & (np.abs(sy % 100 - 50) < 25)
    assert inner.sum() > 1000
    assert np.array_equal(mask[inner], (sx // 100 + 8 * (sy // 100))[inner])
    if points == "none":
        return
    seen = 0
    for i, pts in enumerate(np.asarray(b["points"])):
        for (px, py), (ax, ay) in zip(pts, at):
            u, v = int(px), int(py)
            if 1 <= px < 47 and 1 <= py < 47:
                seen += 1
                assert abs(image[i, 0, v, u] - ax) < 20 and abs(image[i, 1, v, u] - ay) < 20
    assert seen > 12


def test_prime_for_refuses_stored_tensors_with_followers(tmp_path: Path) -> None:
    table = {"image": [str(tmp_path / "a.png")], "mask": [str(tmp_path / "a.png")]}
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(tmp_path / "a.png")
    file = forebay.index.File()
    forebay.index.table(str(tmp_path / "ds"), table, file_columns={c: file for c in table})
    p = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=1),
        forebay.Image(),
        forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image"),
    ).transform(forebay.Resize((4, 4), interpolation=forebay.Interpolation.AREA))
    with pytest.raises(ValueError, match="belong to image"):
        forebay.priming.plan_prime(p, store=forebay.options.PrimeStore.OUTPUT)
