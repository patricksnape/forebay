"""Image batches report each item's source rectangle and flip (batch["crop"], batch["flip"]) as
its decode drew them: a bright square at a known source position, carried by
forebay.geometric.crop_points, lands where the square lands in the output, through random resized
crops with flips, short-edge resizes (detectron2) with flips, and centre crops."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
PIL = pytest.importorskip("PIL.Image")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import forebay as fb  # noqa: E402
from forebay.tools.index_files import File, index_table  # noqa: E402

N = 40


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    d = tmp_path_factory.mktemp("crops")
    rng = np.random.default_rng(0)
    rows, centres = [], []
    for i in range(N):
        h, w = int(rng.integers(160, 260)), int(rng.integers(160, 300))
        im = np.full((h, w, 3), 40, np.uint8)
        cx, cy = int(rng.integers(30, w - 30)), int(rng.integers(30, h - 30))
        im[cy - 5:cy + 6, cx - 5:cx + 6] = 250
        p = d / f"{i:03d}.png"
        PIL.fromarray(im).save(p)  # (lossless: the square stays sharp)
        rows.append({"image": str(p), "label": 0, "width": w, "height": h})
        centres.append((cx + 0.5, cy + 0.5))  # (continuous coordinates: the square's centre)
    index_table(str(d), rows, files={"image": File()})
    return str(d), np.asarray(centres)


def landed(img):
    """The bright square's centroid in an output image [3, H, W] (continuous coordinates)."""
    g = img.float().mean(0)
    m = (g > 145).float()
    if m.sum() < 4:
        return None
    yy, xx = torch.meshgrid(torch.arange(g.shape[0], device=g.device), torch.arange(g.shape[1], device=g.device),
                            indexing="ij")
    return float((m * xx).sum() / m.sum()) + 0.5, float((m * yy).sum() / m.sum()) + 0.5


@pytest.mark.parametrize("mode,resize", [(fb.Crop.RANDOM_RESIZED, fb.Resize.GPU), (fb.Crop.SHORT_EDGE, fb.Resize.GPU),
                                         (fb.Crop.CENTER, fb.Resize.GPU), (fb.Crop.RANDOM_RESIZED, fb.Resize.CPU),
                                         (fb.Crop.CENTER, fb.Resize.CPU)])
def test_square_lands_where_crop_points_says(ds, mode, resize):
    """(PNG items: resize=fb.Resize.CPU decodes lossless images whole on the decode threads, as the GPU path.)"""
    uri, centres = ds
    p = fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=8, seed=5))
    if mode is fb.Crop.RANDOM_RESIZED:
        p = p.image(size=96, scale=(0.5, 1.0), flip=True, resize=resize)
    elif mode is fb.Crop.SHORT_EDGE:
        p = p.image(crop=fb.Crop.SHORT_EDGE, short_edge=(120, 140), max_size=200, size_divisibility=32, flip=True)
    else:
        p = p.image(size=96, crop=fb.Crop.CENTER, crop_resize=112, resize=resize)
    it = iter(p.to_torch("cuda:0"))
    errs, flips = [], 0
    for k, (_, b) in enumerate(it):
        assert "crop" in b and "flip" in b
        assert b["failures"] == 0
        rows = np.asarray(b["row"])
        oh, ow = b["image"].shape[-2:]
        pts = fb.geometric.crop_points(centres[rows][:, None], np.asarray(b["crop"]), (oh, ow), fb.Coords.CONTINUOUS,
                                       np.asarray(b["flip"]))[:, 0]
        flips += int(np.asarray(b["flip"]).sum())
        for j in range(len(rows)):
            x, y = pts[j]
            if not (12 < x < ow - 12 and 12 < y < oh - 12):
                continue  # (cut by the crop's edge: no clean centroid)
            got = landed(b["image"][j])
            assert got is not None, (mode, j, (x, y))
            errs.append(max(abs(got[0] - x), abs(got[1] - y)))
        if k == 5:
            break
    it.close()
    assert len(errs) >= 10 and max(errs) < 1.0, (mode, max(errs) if errs else None, len(errs))
    if mode is not fb.Crop.CENTER:
        assert flips > 0  # (the flipped items were checked too)


@pytest.mark.parametrize("resize", [fb.Resize.GPU, fb.Resize.CPU])
def test_bicubic_matches_pil(tmp_path, resize):
    """interpolation=fb.Interpolation.BICUBIC: each item == PIL's antialiased bicubic resize of its crop (the crop
    the batch reports), to within rounding; bilinear differs more."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(16):
        h, w = int(rng.integers(300, 420)), int(rng.integers(300, 480))
        yy, xx = np.mgrid[0:h, 0:w]
        im = np.stack([(np.sin(xx / 7.0) * 100 + 128), (np.cos(yy / 5.0) * 100 + 128), ((xx + yy) % 256)], -1)
        p = tmp_path / f"{i:03d}.jpg"
        PIL.fromarray(im.astype(np.uint8)).save(p, quality=100)
        rows.append({"image": str(p), "label": 0, "width": w, "height": h})
    index_table(str(tmp_path), rows, files={"image": File()})
    errs = {}
    for interp in (fb.Interpolation.BICUBIC, fb.Interpolation.BILINEAR):
        p = fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path)), batch=8, seed=2)).image(
            size=96, scale=(0.3, 1.0), flip=False, resize=resize, interpolation=interp, dct_scaling=False)
        it = iter(p.to_torch("cuda:0"))
        _, b = next(it)
        it.close()
        assert b["failures"] == 0
        e = []
        for j, r in enumerate(np.asarray(b["row"])):
            x, y, cw, ch = (float(v) for v in np.asarray(b["crop"])[j])
            src = PIL.open(rows[r]["image"]).convert("RGB")
            ref = np.asarray(src.resize((96, 96), PIL.Resampling.BICUBIC, box=(x, y, x + cw, y + ch))).astype(np.float32)
            got = b["image"][j].permute(1, 2, 0).cpu().numpy().astype(np.float32)
            e.append(np.abs(got - ref).mean())
        errs[interp] = float(np.mean(e))
    bic, bil = errs[fb.Interpolation.BICUBIC], errs[fb.Interpolation.BILINEAR]
    assert bic < 1.0 and bic < bil, errs
