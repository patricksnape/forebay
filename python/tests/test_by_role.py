"""Roles are declared once, on the source (`role=`, `belongs_to=`) or by the `.map` that adds a key
(`targets=`), and never on a column's `Kind`; the stages find their columns by role.

`Pipeline.mosaic` moves the image's `BOXES` follower and its companions, checked against the torch
reference of the mosaic (`forebay.mosaic.apply_reference`) whether the boxes are a ragged source or
lists a `.map` adds; `Pipeline.heatmaps` draws the image's points follower in the coordinates its
role says, checked against `forebay.heatmap.apply_reference`. `Plan.attributes()` gives the
attributes of what the plan samples, with no source."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay.keys import length_of
from forebay.options import Coords

torch = pytest.importorskip("torch")

N, S = 8, 64


def _dataset(tmp_path: Path) -> forebay.Dataset:
    rng = np.random.default_rng(1)
    images, boxes, cls, pts = [], [], [], []
    for i in range(N):
        h, w = int(rng.integers(40, 80)), int(rng.integers(40, 80))
        images.append(rng.integers(0, 256, (h, w, 3), np.uint8))
        k = int(rng.integers(1, 5))
        x0, y0 = rng.uniform(0, w * 0.6, k), rng.uniform(0, h * 0.6, k)
        boxes.append(
            np.stack(
                [x0, y0, x0 + rng.uniform(4, w * 0.4, k), y0 + rng.uniform(4, h * 0.4, k)], 1
            ).astype(np.float32)
        )
        cls.append(rng.integers(0, 80, k).astype(np.int64))
        pts.append(rng.uniform(0, 30, (5, 2)).astype(np.float32))
    path = str(tmp_path / "ds")
    writer.write(
        path,
        {
            "image": writer.Image(),
            "boxes": writer.Tensor(forebay.DType.FLOAT32, (None, 4)),
            "cls": writer.Tensor(forebay.DType.INT64, (None,)),
            "pts": writer.Tensor(forebay.DType.FLOAT32, (5, 2)),
        },
        [{"image": images, "boxes": boxes, "cls": cls, "pts": pts}],
    )
    return forebay.Dataset(path)


def _plan(ds: forebay.Dataset) -> forebay.Plan:
    return forebay.Plan(ds, global_batch_size=N, seed=0, shuffle=forebay.Shuffle.NONE)


def _first(pipe: forebay.Pipeline) -> dict:
    _, b = next(pipe.to_torch("cpu").steps())
    return b


def _unpad(values: object, lengths: object) -> list[np.ndarray]:
    v, n = np.asarray(values), np.asarray(lengths)
    return [v[i, : n[i]] for i in range(len(n))]


SIZE = forebay.ResizeShortestEdge(S, max_size=S), forebay.Pad(multiple_of=S)
M = forebay.Mosaic(imgsz=S, degrees=5.0)


def test_mosaic_finds_the_boxes_and_classes_by_role(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    # (padded: the sizing transforms move followers of shape (B, n, ...))
    srcs = (
        forebay.Image(),
        forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=6),
        forebay.Tensor("cls", belongs_to="boxes", pad=6),
    )
    before = _first(forebay.Pipeline(_plan(ds), *srcs).transform(*SIZE))
    got = _first(forebay.Pipeline(_plan(ds), *srcs).transform(*SIZE).mosaic(M))
    from forebay import mosaic as MO

    boxes, cls = (
        _unpad(before["boxes"], before[length_of("boxes")]),
        _unpad(before["cls"], before[length_of("cls")]),
    )
    img, ref_boxes, ref_cls = MO.apply_reference(
        before["image"],
        np.asarray(before["image_size"]),
        [torch.from_numpy(b) for b in boxes],
        [torch.from_numpy(c) for c in cls],
        M,
        np.asarray(before["draw"]),
        draws=MO.params(M, before["draw"]),
    )
    assert torch.equal(got["image"], img)
    gb, gc = (
        _unpad(got["boxes"], got[length_of("boxes")]),
        _unpad(got["cls"], got[length_of("cls")]),
    )
    for i in range(N):
        np.testing.assert_allclose(gb[i], np.asarray(ref_boxes[i]), atol=1e-3)
        np.testing.assert_array_equal(gc[i], np.asarray(ref_cls[i]))

    # The same boxes and classes, added by a map as lists.
    def attach(b: dict) -> dict:
        rows = np.asarray(b["row"])
        b["bx"] = [torch.from_numpy(boxes[int(r)]) for r in rows]
        b["cl"] = [torch.from_numpy(cls[int(r)]) for r in rows]
        return b

    mapped = _first(
        forebay.Pipeline(_plan(ds), forebay.Image())
        .transform(*SIZE)
        .map(
            attach,
            targets={
                "bx": forebay.Target(forebay.Role.BOXES, belongs_to="image"),
                "cl": forebay.Target(belongs_to="bx"),
            },
        )
        .mosaic(M)
    )
    assert torch.equal(mapped["image"], img)
    for i in range(N):
        np.testing.assert_allclose(np.asarray(mapped["bx"][i]), gb[i], atol=1e-6)
        np.testing.assert_array_equal(np.asarray(mapped["cl"][i]), gc[i])


def test_stages_refuse_what_no_role_declares(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    with pytest.raises(ValueError, match="found none"):
        forebay.Pipeline(_plan(ds), forebay.Image(), forebay.Tensor("boxes")).mosaic(M)
    with pytest.raises(ValueError, match="no companion"):
        forebay.Pipeline(
            _plan(ds),
            forebay.Image(),
            forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image"),
        ).mosaic(M)
    with pytest.raises(ValueError, match="not declared an image"):
        forebay.Pipeline(_plan(ds), forebay.Image()).map(
            lambda b: b, targets={"bx": forebay.Target(forebay.Role.BOXES, belongs_to="rgb")}
        )
    with pytest.raises(ValueError, match="found none"):
        forebay.Pipeline(_plan(ds), forebay.Image(), forebay.Tensor("pts")).heatmaps(
            forebay.Heatmaps()
        )


@pytest.mark.parametrize(
    ("role", "coords"),
    [(forebay.Role.POINTS, Coords.CONTINUOUS), (forebay.Role.POINTS_INDEX, Coords.INDEX)],
)
def test_heatmaps_draw_the_points_in_their_roles_coordinates(
    tmp_path: Path, role: forebay.Role, coords: Coords
) -> None:
    from forebay.heatmap import apply_reference

    ds = _dataset(tmp_path)
    hm = forebay.Heatmaps(sigma=1.5, stride=4)
    b = _first(
        forebay.Pipeline(
            _plan(ds), forebay.Image(), forebay.Tensor("pts", role=role, belongs_to="image")
        )
        .transform(forebay.Resize((S, S)))
        .heatmaps(hm)
    )
    ref = apply_reference(b["pts"], hm, S, S, coords)
    torch.testing.assert_close(b["heatmap"], ref, atol=1e-5, rtol=0)


def test_kinds_hold_no_role() -> None:
    k = forebay.kinds.Kind(forebay.Codec.RAW, forebay.DType.FLOAT32, (436, 1024, 2))
    assert k.as_dict() == {"codec": "raw", "dtype": "float32", "shape": [436, 1024, 2]}
    assert forebay.kinds.Kind.from_dict({**k.as_dict(), "role": "vector_field"}) == k
    assert forebay.kinds.infer("a.flo", 12) == forebay.kinds.Kind(
        forebay.Codec.RAW, forebay.DType.FLOAT32
    )


def test_plan_attributes_need_no_source(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    a, ref = _plan(ds).attributes(), forebay.attributes(ds)
    assert a.rows == ref.rows == N and list(a.keys()) == list(ref.keys())
