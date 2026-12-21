"""Followers get the plan's crop box and its jitter (`forebay._declare.follow_crops`).

landmarks_rwsa's layout: one sample per face box of an image row (`forebay.Rows(within="faces", crop="box")`),
decoded as a one-frame clip of the box with a jitter of its size and shift, then resized. The face's landmarks,
in source pixels, follow the image natively (the geometric executor) from the crop the engine reports. The
reference is the zoo's own construction: `forebay.geometric.crop_points` of the reported crop, in plain NumPy. Boxes
follow too, against `crop_boxes`."""

from __future__ import annotations

import os

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import _declare as D
from forebay.options import Role

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)

FACES = [
    (0, (2.0, 3.0, 40.0, 45.0)),
    (0, (20.0, 10.0, 60.0, 50.0)),
    (1, (0.0, 0.0, 30.0, 32.0)),
    (2, (5.0, 1.0, 61.0, 57.0)),
    (3, (8.0, 8.0, 40.0, 40.0)),
    (3, (30.0, 20.0, 63.0, 60.0)),
]
S = 24


@pytest.fixture(scope="module")
def images(tmp_path_factory: pytest.TempPathFactory) -> str:
    d = tmp_path_factory.mktemp("follow-crop")
    paths = []
    rng = np.random.default_rng(0)
    for r in range(4):
        p = d / f"{r}.png"
        Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(p)
        paths.append(str(p))
    out = str(d / "ds")
    forebay.index.table(
        out, {"image": paths, "source": paths}, file_columns={"image": forebay.index.File()}
    )
    ann = forebay.annotations.annotate(forebay.Dataset(out), "faces")
    cols = forebay.units.box_columns("box")
    ann.from_table(
        {
            "path": [paths[r] for r, _ in FACES],
            **{c: [bx[k] for _, bx in FACES] for k, c in enumerate(cols)},
        },
        on="path",
        box="box",
        columns={c: forebay.annotations.Numeric() for c in cols},
    )
    ann.commit()
    return out


def _landmarks() -> np.ndarray:
    """Per face, 5 points inside its box (pixel-index coordinates) and the box itself."""
    rng = np.random.default_rng(1)
    out = []
    for _, (x0, y0, x1, y1) in FACES:
        out.append(np.stack([rng.uniform(x0, x1 - 1, 5), rng.uniform(y0, y1 - 1, 5)], 1))
    return np.asarray(out, np.float32)


class _Attach:
    """The faces' source-pixel landmarks and boxes by unit."""

    def __init__(self) -> None:
        self.lmk = _landmarks()
        self.box = np.asarray([bx for _, bx in FACES], np.float32)[:, None, :]

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        out = dict(b)
        unit = np.asarray(b["unit"])
        out["lmk"], out["faceboxes"] = self.lmk[unit], self.box[unit]
        if not isinstance(
            b["image"], np.ndarray
        ):  # (a torch batch: the targets on the image's device)
            import torch

            dev = b["image"].device
            out["lmk"] = torch.as_tensor(out["lmk"], device=dev)
            out["faceboxes"] = torch.as_tensor(out["faceboxes"], device=dev)
        return out


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_followers_take_the_plan_crop_and_jitter(images: str, device: str) -> None:
    ds = forebay.Dataset(images)
    srcs = [
        D.image("image"),
        D.follower("lmk", Role.POINTS_INDEX, "image"),
        D.follower("faceboxes", Role.BOXES, "image"),
    ]
    plan = forebay.Plan(
        ds,
        global_batch_size=3,
        seed=2,
        last=forebay.Last.PARTIAL,
        units=forebay.Rows(within="faces", crop="box", jitter=(0.2, 0.1)),
    )
    pipe = (
        forebay.Pipeline(plan, forebay.Image())
        .transform(forebay.Resize((S, S)))
        .map(_Attach())
        .map(D.follow_crops(srcs))
    )
    pipe = pipe.to_numpy() if device == "cpu" else pipe.to_torch("cuda:0")
    ref = _Attach()
    seen = 0
    jittered = 0
    for _, b in pipe.epoch(0):
        unit = np.asarray(b["unit"])
        crop = np.asarray(b["crop"])
        host = {
            k: np.asarray(b[k].cpu() if hasattr(b[k], "cpu") else b[k])
            for k in ("lmk", "faceboxes")
        }
        want = forebay.geometric.crop_points(ref.lmk[unit], crop, S, coords=forebay.Coords.INDEX)
        np.testing.assert_allclose(host["lmk"], want, atol=2e-3)
        want_box = forebay.geometric.crop_boxes(ref.box[unit], crop, S)
        np.testing.assert_allclose(host["faceboxes"], want_box, atol=2e-3)
        bx = np.asarray([FACES[u][1] for u in unit.tolist()])
        jittered += int((np.abs(crop[:, :2] - bx[:, :2]) > 1e-3).any(1).sum())
        seen += len(unit)
    assert seen == len(FACES) and jittered > 0


def test_follow_crops_needs_followers() -> None:
    with pytest.raises(ValueError, match="has no followers"):
        D.follow_crops([D.image("image")])
