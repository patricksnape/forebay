"""Spatial targets follow the image decoder's crops: masks, points and boxes after RandomResizedCrop and HFlip."""
import os

import numpy as np
import pytest

import forebay as fb
from forebay import _forebay

gpu = pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
                         reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA GPU")

S = 64  # (the stored images' side)


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    """32 rows: a 64 x 64 PNG with a bright square, the square as a uint8 mask tensor and a mask PNG (label 7),
    and its four corners as points and one box."""
    from PIL import Image

    d = tmp_path_factory.mktemp("follow")
    rng = np.random.default_rng(0)
    cols: dict[str, list[str]] = {"image": [], "mask": [], "mask_png": [], "pts": [], "box": []}
    for i in range(32):
        y0, x0 = (int(v) for v in rng.integers(4, S - 28, 2))
        img = np.full((S, S, 3), 20, np.uint8)
        img[y0:y0 + 24, x0:x0 + 24] = 235
        m = np.zeros((S, S), np.uint8)
        m[y0:y0 + 24, x0:x0 + 24] = 7
        Image.fromarray(img).save(d / f"{i}.png")
        Image.fromarray(np.repeat(m[..., None], 3, 2)).save(d / f"{i}_m.png")
        (d / f"{i}.mask").write_bytes(m.tobytes())
        # (pixel-index corners of the square, and the square as a continuous xyxy box)
        pts = np.array([[x0, y0], [x0 + 23, y0], [x0, y0 + 23], [x0 + 23, y0 + 23]], np.float32)
        (d / f"{i}.pts").write_bytes(pts.tobytes())
        (d / f"{i}.box").write_bytes(np.array([[x0, y0, x0 + 24, y0 + 24]], np.float32).tobytes())
        for k, suffix in (("image", ".png"), ("mask_png", "_m.png"), ("mask", ".mask"), ("pts", ".pts"),
                          ("box", ".box")):
            cols[k].append(str(d / f"{i}{suffix}"))
    out = str(d / "ds")
    fb.index.table(out, {**cols, "label": list(range(32))}, files={k: fb.index.File() for k in cols})
    return fb.Dataset(out)


def _pipe(ds, **transform):
    p = (fb.Pipeline(fb.Plan(ds, global_batch_size=8, seed=0))
         .image().image(column="mask_png")
         .tensor("mask", fb.DType.UINT8, (S, S)).tensor("pts", fb.DType.FLOAT32, (4, 2))
         .tensor("box", fb.DType.FLOAT32, (1, 4)))
    return p.transform(fb.RandomResizedCrop(32, scale=(0.3, 1.0)), fb.HFlip(), **transform)


TARGETS = {"mask": fb.Role.MASK, "mask_png": fb.Role.MASK, "pts": fb.Role.POINTS_INDEX, "box": fb.Role.BOXES}


def _check(b):
    img = np.asarray(b["image"])[:, 0]
    mask = np.asarray(b["mask"])
    mpng = np.asarray(b["mask_png"])[:, 0]
    assert set(np.unique(mask)) <= {0, 7} and set(np.unique(mpng)) <= {0, 7}  # (nearest: labels never blend)
    assert np.array_equal(mask, mpng)  # (the tensor and the decoded mask: one crop, one filter)
    flips = np.asarray(b["flip"])
    assert flips.any() and not flips.all()
    for i in range(len(img)):
        lit, m = img[i] > 127, mask[i] == 7
        if m.sum() < 4:
            continue  # (the crop missed the square)
        assert (lit & m).sum() / (lit | m).sum() > 0.8, i
        ys, xs = np.nonzero(m)
        p = np.asarray(b["pts"])[i]
        box = np.clip(np.asarray(b["box"])[i, 0], 0, 32)  # (boxes are mapped, not clipped: the output clips the mask)
        # (the corners and the box bound the mask's pixels, to a pixel of resampling)
        assert abs(box[0] - xs.min()) <= 1.5 and abs(box[2] - (xs.max() + 1)) <= 1.5, (i, box, xs.min(), xs.max())
        assert abs(box[1] - ys.min()) <= 1.5 and abs(box[3] - (ys.max() + 1)) <= 1.5
        inside = (p[:, 0] >= 0) & (p[:, 0] < 32) & (p[:, 1] >= 0) & (p[:, 1] < 32)
        for x, y in p[inside]:
            yi, xi = min(int(round(y)), 31), min(int(round(x)), 31)
            assert m[yi, xi] or m[max(0, int(y) - 1):int(y) + 2, max(0, int(x) - 1):int(x) + 2].any()


def test_targets_follow_the_decoders_crops_on_the_cpu(ds):
    for _, (_, b) in zip(range(3), _pipe(ds, targets=TARGETS).to_numpy()):
        _check(b)


def test_targets_named_by_a_later_chain_follow(ds):
    later = {k: r for k, r in TARGETS.items() if k != "mask_png"}  # (an image column follows only from the sizing chain)
    p = _pipe(ds, targets=TARGETS)
    q = _pipe(ds, targets={"mask_png": fb.Role.MASK}).transform(fb.HFlip(0.0), targets=later)
    for (_, (_, a)), (_, (_, b)) in zip(zip(range(2), p.to_numpy()), zip(range(2), q.to_numpy())):
        for k in ("image", "mask", "mask_png", "pts", "box"):
            assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k


def test_a_mask_image_column_sized_as_a_photo_is_refused(ds):
    p = _pipe(ds)  # (mask_png sized with the images, bilinear: no targets named)
    with pytest.raises(ValueError, match=r"mask_png \(MASK\)"):
        p.transform(fb.HFlip(0.0), targets={"mask_png": fb.Role.MASK})


def test_a_mask_stored_at_another_size_is_refused(tmp_path):
    from PIL import Image

    paths, masks = [], []
    for i in range(4):
        Image.fromarray(np.full((32, 32, 3), 9, np.uint8)).save(tmp_path / f"{i}.png")
        Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(tmp_path / f"{i}_m.png")
        paths.append(str(tmp_path / f"{i}.png"))
        masks.append(str(tmp_path / f"{i}_m.png"))
    root = str(tmp_path / "ds")
    fb.index.table(root, {"image": paths, "m": masks}, files={"image": fb.index.File(), "m": fb.index.File()})
    p = (fb.Pipeline(fb.Plan(fb.Dataset(root), global_batch_size=2, seed=0)).image().image(column="m")
         .transform(fb.RandomResizedCrop(8), targets={"m": fb.Role.MASK}))
    with pytest.raises(ValueError, match="stored at the same size"):
        next(iter(p.to_numpy()))


@gpu
def test_targets_follow_on_the_gpu_as_on_the_cpu(ds):
    cpu = [b for _, (_, b) in zip(range(3), _pipe(ds, targets=TARGETS).to_numpy())]
    dev = [b for _, (_, b) in zip(range(3), _pipe(ds, targets=TARGETS).to_numpy(0))]
    for a, b in zip(cpu, dev):
        _check(b)
        for k in ("mask", "mask_png"):
            assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
        for k in ("pts", "box"):
            assert np.allclose(np.asarray(a[k]), np.asarray(b[k]), atol=1e-4), k
