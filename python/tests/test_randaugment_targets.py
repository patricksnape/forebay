"""Boxes, masks, points and the other targets of an image follow RandAugment's moving ops.

The image itself is the reference where it can be: RandAugment's own path draws its pixels."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import randaugment
from forebay.geometric import apply, apply_reference, params, params_reference

N, H, W = 64, 72, 96
KEYS = np.arange(N, dtype=np.int64) * 7919 + 3
MOVING = tuple(sorted(randaugment.GEOMETRIC))
#: Every layer moves the image, so many samples compose several maps.
RA = forebay.RandAugment(n=3, p=1.0, ops=MOVING, fill=(0, 0, 0))
gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
DEVICES = ["cpu", pytest.param("cuda", marks=gpu)]


def _blobs() -> tuple[np.ndarray, np.ndarray]:
    """A white rectangle in each black image, and its box."""
    x = np.zeros((N, 3, H, W), np.uint8)
    boxes = np.zeros((N, 2, 4), np.float32)  # (the second row is padding)
    rng = np.random.default_rng(0)
    for i in range(N):
        x0, y0 = int(rng.integers(4, W - 40)), int(rng.integers(4, H - 32))
        x[i, :, y0 : y0 + 24, x0 : x0 + 30] = 255
        boxes[i, 0] = (x0, y0, x0 + 30, y0 + 24)
    return x, boxes


def _to(v: np.ndarray, device: str) -> Any:
    if device == "cpu":
        return v
    import torch

    return torch.as_tensor(v).to(device)


def _host(v: Any) -> np.ndarray:
    return v if isinstance(v, np.ndarray) else v.cpu().numpy()


def _run(batch: dict[str, Any], targets: dict[str, forebay.Role], ra: Any, device: str) -> Any:
    from forebay.augment import Augment

    stage = Augment((ra,), ("image",), {"image": forebay.Role.IMAGE, **targets})
    out = stage({"draw": KEYS, **{k: _to(v, device) for k, v in batch.items()}})
    return {k: _host(v) for k, v in out.items()}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op", [*MOVING, "all"])
def test_targets_land_where_the_image_does(op: str, device: str) -> None:
    x, boxes = _blobs()
    ra = RA if op == "all" else forebay.RandAugment(n=1, p=1.0, ops=(op,), fill=(0, 0, 0))
    corners = boxes[:, 0][:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(N, 4, 2)
    batch = {"image": x, "mask": (x[:, 0] > 0).astype(np.uint8), "boxes": boxes, "points": corners}
    roles = {"mask": forebay.Role.MASK, "boxes": forebay.Role.BOXES, "points": forebay.Role.POINTS}
    out = _run(batch, roles, ra, device)
    image = out["image"][:, 0].astype(np.float32)
    if out["image"].dtype != np.uint8:
        image *= 255
    mask = out["mask"].astype(bool)
    assert (out["mask"] != batch["mask"]).any(axis=(1, 2)).sum() > N // 2
    # The image is resampled once a layer and the mask once, so only edge pixels may differ.
    assert not (mask & (image < 1)).any() and not (~mask & (image > 254)).any()
    seen = 0
    for m, b, p in zip(mask, out["boxes"][:, 0], out["points"], strict=True):
        np.testing.assert_allclose(b, [*p.min(0), *p.max(0)], atol=1e-3)
        ys, xs = np.nonzero(m)
        if not len(xs):
            continue
        # The box encloses the moved mask,
        assert xs.min() + 1 >= b[0] and ys.min() + 1 >= b[1]
        assert xs.max() <= b[2] and ys.max() <= b[3]
        # and tightly, when it lies within the image.
        if b[0] >= 0 and b[1] >= 0 and b[2] <= W and b[3] <= H and op != "all":
            extent = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            np.testing.assert_allclose(extent, b, atol=2.0)
            seen += 1
    assert op == "all" or seen > 5
    assert not out["boxes"][:, 1].any()


@pytest.mark.parametrize("device", DEVICES)
def test_what_leaves_the_image_between_layers_stays_gone(device: str) -> None:
    ra = forebay.RandAugment(n=2, p=1.0, m=10, mstd=0, ops=("TranslateXRel",), fill=(0, 0, 0))
    x = np.full((N, 3, H, W), 255, np.uint8)
    out = _run({"image": x, "mask": x[:, 0] // 255}, {"mask": forebay.Role.MASK}, ra, device)
    whole, between = randaugment.maps_reference(ra, KEYS, H, W)
    back = np.abs(whole[:, 0, 2]) < 1e-9
    assert back.sum() > N // 4 and (np.abs(between[back, 0, 0, 2]) > 40).all()
    filled = out["image"][:, 0] == 0
    assert filled[back].any(axis=(1, 2)).all()
    np.testing.assert_array_equal(out["mask"] == 0, filled)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_the_draws_are_the_reference_s(n: int) -> None:
    ra = forebay.RandAugment(n=n)
    got, want = params((ra,), KEYS, H, W), params_reference((ra,), KEYS, H, W)
    assert got["between"].shape == (N, n - 1, 3, 3)
    for k in ("inv", "fwd", "affine_inv", "between"):
        np.testing.assert_allclose(got[k], want[k], atol=1e-9, err_msg=k)
    assert got["affine"] and want["affine"]
    np.testing.assert_allclose(got["fill"], want["fill"])


def test_it_takes_no_other_geometric_op() -> None:
    for draw in (params, params_reference):
        with pytest.raises(ValueError, match="no other geometric op"):
            draw((forebay.HFlip(), RA), KEYS, H, W)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("clip", [False, True], ids=["images", "clips"])
def test_every_role_matches_the_reference(device: str, clip: bool) -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    lead = (N, 2) if clip else (N,)
    batch = {
        "mask": rng.integers(0, 9, (*lead, H, W), np.uint8),
        "depth": rng.random((*lead, 1, H, W), np.float32),
        "flow": rng.normal(size=(*lead, 2, H, W)).astype(np.float32),
        "points": (rng.random((N, 5, 2)) * 60).astype(np.float32),
        "index": (rng.random((N, 5, 2)) * 60).astype(np.float32),
        "boxes": np.sort(rng.random((N, 3, 2, 2)) * 60, axis=2).reshape(N, 3, 4).astype(np.float32),
        "K": np.tile(np.eye(3, dtype=np.float32) * 50, (N, 1, 1)),
    }
    R = forebay.Role
    roles = (R.MASK, R.DEPTH, R.VECTOR_FIELD, R.POINTS, R.POINTS_INDEX, R.BOXES, R.INTRINSICS)
    targets = dict(zip(batch, roles, strict=True))
    ra = forebay.RandAugment(n=3, p=0.9, ops=(*MOVING, "Invert"))
    got = apply({k: _to(v, device) for k, v in batch.items()}, (ra,), targets, KEYS)
    tensors = {k: torch.as_tensor(v) for k, v in batch.items()}
    want = apply_reference(tensors, (ra,), targets, KEYS)
    for k in batch:
        g, w = _host(got[k]).astype(np.float64), want[k].numpy().astype(np.float64)
        # (nearest: a point within rounding of a pixel's edge)
        off = np.abs(g - w) > (0 if k == "mask" else 2e-3)
        assert off.mean() < (1e-3 if k in ("mask", "depth", "flow") else 1e-9), k


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> forebay.Dataset:
    root = tmp_path_factory.mktemp("ra-targets")
    x, boxes = _blobs()
    files: dict[str, list[Any]] = {"image": [], "mask": [], "boxes": []}
    for i in range(24):
        for name in ("image", "mask"):
            a = x[i].transpose(1, 2, 0) if name == "image" else x[i, 0]
            path = root / f"{name}{i}.png"
            Image.fromarray(a).save(path)
            files[name].append(str(path))
        files["boxes"].append(boxes[i, :1])
    forebay.index.table(
        str(root / "ds"), files, file_columns={c: forebay.index.File() for c in ("image", "mask")}
    )
    return forebay.Dataset(str(root / "ds"))


MASK = forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image")
BOXES = forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=3)


def _pipe(ds: forebay.Dataset, *targets: Any) -> forebay.Pipeline:
    plan = forebay.Plan(ds, global_batch_size=8, seed=1)
    return forebay.Pipeline(plan, forebay.Image(), *targets).transform(
        forebay.RandomResizedCrop((H, W), scale=(0.6, 1.0)), forebay.HFlip(), RA
    )


@pytest.mark.parametrize("device", DEVICES)
def test_a_pipeline_moves_them_after_the_decoder_s_crops(ds: forebay.Dataset, device: str) -> None:
    pipe = _pipe(ds, MASK, BOXES)
    pipe = pipe.to_numpy() if device == "cpu" else pipe.to_torch("cuda:0")
    pipe.check()
    boxed = 0
    for step, b in pipe.steps():
        image, mask = _host(b["image"]), _host(b["mask"])
        image = image[:, 0] if image.dtype == np.uint8 else image[:, 0] * 255
        mask = mask.reshape(image.shape)
        # The decoder's crop blends the image's edges and not the mask's.
        assert ((mask > 127) != (image > 127)).mean() < 0.02
        for m, box in zip(mask > 127, _host(b["boxes"]), strict=True):
            ys, xs = np.nonzero(m)
            if len(xs):
                assert xs.min() + 2 >= box[0, 0] and xs.max() - 1 <= box[0, 2]
                assert ys.min() + 2 >= box[0, 1] and ys.max() - 1 <= box[0, 3]
                boxed += 1
            assert not box[1:].any()
        if step == 5:
            break
    assert boxed > 20


@gpu
@pytest.mark.parametrize("target", [MASK, BOXES], ids=["mask", "boxes"])
def test_the_delivery_thread_makes_python_s_batches(ds: forebay.Dataset, target: Any) -> None:
    from native_path import both

    pipe = _pipe(ds, target).to_torch("cuda:0")
    both(pipe, stages=len(pipe._maps))
