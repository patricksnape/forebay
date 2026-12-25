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
from forebay.options import Crop  # noqa: E402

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
        im[cy - 5 : cy + 6, cx - 5 : cx + 6] = 250
        p = d / f"{i:03d}.png"
        # Lossless: the square stays sharp.
        PIL.fromarray(im).save(p)
        rows.append({"image": str(p), "label": 0, "width": w, "height": h})
        # Continuous coordinates: the square's centre.
        centres.append((cx + 0.5, cy + 0.5))
    fb.index.table(str(d), rows, file_columns={"image": fb.index.File()})
    return str(d), np.asarray(centres)


def landed(img):
    """The bright square's centroid in an output image [3, H, W] (continuous coordinates)."""
    g = img.float().mean(0)
    m = (g > 145).float()
    if m.sum() < 4:
        return None
    yy, xx = torch.meshgrid(
        torch.arange(g.shape[0], device=g.device),
        torch.arange(g.shape[1], device=g.device),
        indexing="ij",
    )
    return float((m * xx).sum() / m.sum()) + 0.5, float((m * yy).sum() / m.sum()) + 0.5


@pytest.mark.parametrize(
    "mode,resize",
    [
        (Crop.RANDOM_RESIZED, fb.ResizeOn.GPU),
        (Crop.SHORT_EDGE, fb.ResizeOn.GPU),
        (Crop.CENTER, fb.ResizeOn.GPU),
        (Crop.RANDOM_RESIZED, fb.ResizeOn.CPU),
        (Crop.CENTER, fb.ResizeOn.CPU),
    ],
)
def test_square_lands_where_crop_points_says(ds, mode, resize):
    """(PNG items: resize_on=fb.ResizeOn.CPU decodes lossless images whole on the decode threads.)

    (As the GPU path does.)"""
    uri, centres = ds
    plan = fb.Plan(fb.Dataset(uri), global_batch_size=8, seed=5)
    if mode is Crop.RANDOM_RESIZED:
        p = fb.Pipeline(plan, fb.Image(resize_on=resize)).transform(
            fb.RandomResizedCrop(96, scale=(0.5, 1.0)), fb.HFlip()
        )
    elif mode is Crop.SHORT_EDGE:
        p = fb.Pipeline(plan, fb.Image()).transform(
            fb.ResizeShortestEdge((120, 140), max_size=200, divisibility=32), fb.HFlip()
        )
    else:
        p = fb.Pipeline(plan, fb.Image(resize_on=resize)).transform(
            fb.Resize(112), fb.CenterCrop(96)
        )
    it = p.to_torch("cuda:0").steps()
    errs, flips = [], 0
    for k, (_, b) in enumerate(it):
        assert "crop" in b and "flip" in b
        assert b["failures"] == 0
        rows = np.asarray(b["row"])
        oh, ow = b["image"].shape[-2:]
        pts = fb.geometric.crop_points(
            centres[rows][:, None],
            np.asarray(b["crop"]),
            (oh, ow),
            fb.Coords.CONTINUOUS,
            np.asarray(b["flip"]),
        )[:, 0]
        flips += int(np.asarray(b["flip"]).sum())
        for j in range(len(rows)):
            x, y = pts[j]
            if not (12 < x < ow - 12 and 12 < y < oh - 12):
                # Cut by the crop's edge: no clean centroid.
                continue
            got = landed(b["image"][j])
            assert got is not None, (mode, j, (x, y))
            errs.append(max(abs(got[0] - x), abs(got[1] - y)))
        if k == 5:
            break
    it.close()
    assert len(errs) >= 10 and max(errs) < 1.0, (mode, max(errs) if errs else None, len(errs))
    if mode is not Crop.CENTER:
        # The flipped items were checked too.
        assert flips > 0


@pytest.mark.parametrize("resize", [fb.ResizeOn.GPU, fb.ResizeOn.CPU])
def test_bicubic_matches_pil(tmp_path, resize):
    """interpolation=fb.Interpolation.BICUBIC: each item == PIL's antialiased bicubic resize.

    Of its crop (the crop the batch reports), to within rounding; bilinear differs more."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(16):
        h, w = int(rng.integers(300, 420)), int(rng.integers(300, 480))
        yy, xx = np.mgrid[0:h, 0:w]
        im = np.stack(
            [(np.sin(xx / 7.0) * 100 + 128), (np.cos(yy / 5.0) * 100 + 128), ((xx + yy) % 256)], -1
        )
        p = tmp_path / f"{i:03d}.jpg"
        PIL.fromarray(im.astype(np.uint8)).save(p, quality=100)
        rows.append({"image": str(p), "label": 0, "width": w, "height": h})
    fb.index.table(str(tmp_path), rows, file_columns={"image": fb.index.File()})
    errs = {}
    for interp in (fb.Interpolation.BICUBIC, fb.Interpolation.BILINEAR):
        p = fb.Pipeline(
            fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=8, seed=2),
            fb.Image(dct_scaling=False, resize_on=resize),
        ).transform(fb.RandomResizedCrop(96, scale=(0.3, 1.0), interpolation=interp))
        it = p.to_torch("cuda:0").steps()
        _, b = next(it)
        it.close()
        assert b["failures"] == 0
        e = []
        for j, r in enumerate(np.asarray(b["row"])):
            x, y, cw, ch = (float(v) for v in np.asarray(b["crop"])[j])
            src = PIL.open(rows[r]["image"]).convert("RGB")
            ref = np.asarray(
                src.resize((96, 96), PIL.Resampling.BICUBIC, box=(x, y, x + cw, y + ch))
            ).astype(np.float32)
            got = b["image"][j].permute(1, 2, 0).cpu().numpy().astype(np.float32)
            e.append(np.abs(got - ref).mean())
        errs[interp] = float(np.mean(e))
    bic, bil = errs[fb.Interpolation.BICUBIC], errs[fb.Interpolation.BILINEAR]
    assert bic < 1.0 and bic < bil, errs


@pytest.mark.parametrize("filt", list(fb.Interpolation))
@pytest.mark.parametrize("size", [160, 48], ids=["mild", "strong"])
@pytest.mark.parametrize("op", ["random", "centre"])
@pytest.mark.parametrize("subsampling", [0, 2], ids=["444", "420"])
@pytest.mark.parametrize("resize", [fb.ResizeOn.GPU, fb.ResizeOn.CPU])
def test_a_jpeg_crops_as_its_decoded_pixels_do(tmp_path, resize, subsampling, op, size, filt):
    """Only a region of a JPEG is decoded, yet its crops equal those of a PNG of the whole decoded
    image, in the outer two pixels as inside: the region holds the pixels the filter weighs."""
    rng = np.random.default_rng(6)
    rows = {"jpg": [], "png": []}
    for i in range(12):
        h, w = int(rng.integers(300, 420)), int(rng.integers(420, 480))
        blocks = rng.normal(128, 60, (h // 4 + 1, w // 4 + 1, 3))
        im = np.clip(np.kron(blocks, np.ones((4, 4, 1)))[:h, :w], 0, 255).astype(np.uint8)
        jpg, png = tmp_path / f"{i:03d}.jpg", tmp_path / f"{i:03d}.png"
        PIL.fromarray(im).save(jpg, quality=95, subsampling=subsampling)
        PIL.open(jpg).convert("RGB").save(png)
        for kind, p in (("jpg", jpg), ("png", png)):
            rows[kind].append({"image": str(p), "label": i, "width": w, "height": h})
    if op == "random":
        chain = (fb.RandomResizedCrop(size, scale=(0.2, 0.9), interpolation=filt),)
    else:  # (a crop that touches the image's top and bottom)
        chain = (fb.Resize(size, interpolation=filt), fb.CenterCrop(size))
    got = {}
    for kind, r in rows.items():
        d = tmp_path / kind
        d.mkdir()
        fb.index.table(str(d), r, file_columns={"image": fb.index.File()})
        plan = fb.Plan(fb.Dataset(str(d)), global_batch_size=12, seed=1)
        pipe = fb.Pipeline(plan, fb.Image(dct_scaling=False, resize_on=resize)).transform(*chain)
        it = pipe.to_torch("cuda:0").steps()
        _, b = next(it)
        assert b["failures"] == 0
        got[kind] = b["image"].cpu().numpy().astype(int), np.asarray(b["crop"]).copy()
        it.close()
    (jpg, crops), (png, same) = got["jpg"], got["png"]
    assert np.array_equal(crops, same)
    if op == "centre":
        assert np.allclose(crops[:, 1], 0, atol=1e-6)
    off = np.abs(jpg - png)
    ring = np.ones(off.shape[-2:], bool)
    ring[2:-2, 2:-2] = False
    assert off[..., ring].max() <= 1 and off[..., ~ring].max() <= 1, (
        off[..., ring].max(),
        off.max(),
    )


def _textured(rng, h, w):
    """Noise, stripes one and two pixels wide and hard edges: what a wrong filter gets wrong."""
    im = rng.normal(128, 40, (h, w, 3))
    im[: h // 3, ::2] += 90
    im[h // 3 : h // 2, (np.arange(w) // 2) % 2 == 0] -= 90
    im[:, w // 2 :] = 255 - im[:, w // 2 :]
    return np.clip(im, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("filt", ["BILINEAR", "BICUBIC", "LANCZOS"])
@pytest.mark.parametrize("size", [224, 40, 600], ids=["mild", "strong", "upscale"])
@pytest.mark.parametrize("op", ["resize", "crop"])
def test_resizes_are_pils(tmp_path, op, size, filt):
    """The CPU's and the GPU's resizes of textured images: PIL's and each other's, to rounding."""
    rng = np.random.default_rng(5)
    rows, ims = [], []
    for i in range(6):
        # (wide: PIL 13 resizes tall images' columns first)
        h, w = int(rng.integers(300, 420)), int(rng.integers(420, 480))
        ims.append(PIL.fromarray(_textured(rng, h, w)))
        p = tmp_path / f"{i:03d}.png"
        ims[-1].save(p)
        rows.append({"image": str(p), "label": 0, "width": w, "height": h})
    fb.index.table(str(tmp_path), rows, file_columns={"image": fb.index.File()})
    interp = fb.Interpolation[filt]
    if op == "resize":
        sizing = fb.Resize((size, size), interpolation=interp)
    else:
        sizing = fb.RandomResizedCrop(size, scale=(0.3, 1.0), interpolation=interp)
    got = {}
    for resize in (fb.ResizeOn.CPU, fb.ResizeOn.GPU):
        plan = fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=6, seed=2)
        pipe = fb.Pipeline(plan, fb.Image(resize_on=resize)).transform(sizing)
        it = pipe.to_torch("cuda:0").steps()
        _, b = next(it)
        assert b["failures"] == 0
        got[resize] = b["image"].permute(0, 2, 3, 1).cpu().numpy().astype(int)
        crops, order = np.asarray(b["crop"]), np.asarray(b["row"])
        it.close()
    want = []
    for (x, y, cw, ch), r in zip(crops.tolist(), order):
        box = (x, y, x + cw, y + ch)
        want.append(np.asarray(ims[r].resize((size, size), PIL.Resampling[filt], box=box)))
    want = np.stack(want).astype(int)
    cpu, gpu = got[fb.ResizeOn.CPU], got[fb.ResizeOn.GPU]
    pairs = {"cpu": (cpu, want), "gpu": (gpu, want), "cpu against gpu": (cpu, gpu)}
    for name, (a, b) in pairs.items():
        # (2 levels: both passes rounded a sum near a half the other way, a few in a million)
        d = np.abs(a - b)
        assert d.max() <= 2 and (d > 1).mean() < 1e-5, (name, d.max(), (d > 1).mean())


def _area(img, box, size, pad):
    """Area averaging of the box (x, y, w, h) of an HWC image to size x size.

    The reference of Interpolation.AREA: each output pixel averages the source pixels under its
    footprint, weighted by overlap; past the image black (pad) or the edge pixel."""

    def taps(c0, s, n_src, n_out):
        m = np.zeros((n_out, n_src))
        for u in range(n_out):
            a, b = c0 + u * s, c0 + (u + 1) * s
            x = np.floor(a)
            while x < b:
                wgt = min(x + 1, b) - max(x, a)
                if wgt > 0 and (0 <= x < n_src or not pad):
                    m[u, int(min(max(x, 0), n_src - 1))] += wgt / s
                x += 1
        return m

    x, y, w, h = box
    ty, tx = taps(y, h / size, img.shape[0], size), taps(x, w / size, img.shape[1], size)
    # Two matmuls, not a 4-deep loop.
    return np.einsum("ui,ijc,vj->uvc", ty, img.astype(np.float64), tx, optimize=True)


def test_area_reference_is_opencv_inter_area():
    cv2 = pytest.importorskip("cv2")
    img = np.random.default_rng(0).integers(0, 256, (157, 211, 3), dtype=np.uint8)
    for size in (96, 64, 50):
        ref = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64)
        assert np.abs(np.rint(_area(img, (0, 0, 211, 157), size, False)) - ref).max() <= 1


@pytest.mark.parametrize("resize", [fb.ResizeOn.GPU, fb.ResizeOn.CPU])
@pytest.mark.parametrize("crop", [Crop.RANDOM_RESIZED, Crop.NONE])
def test_area_matches_the_reference(tmp_path, resize, crop):
    """interpolation=fb.Interpolation.AREA: each item == the area average of its reported crop.

    Flipped as it reports, to within rounding; letterbox boxes pad black past the image."""
    rng = np.random.default_rng(3)
    rows = []
    for i in range(16):
        h, w = int(rng.integers(300, 420)), int(rng.integers(300, 480))
        im = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        p = tmp_path / f"{i:03d}.png"
        PIL.fromarray(im).save(p)
        rows.append({"image": str(p), "label": 0, "width": w, "height": h})
    fb.index.table(str(tmp_path), rows, file_columns={"image": fb.index.File()})
    area = fb.Interpolation.AREA
    ops = (
        [fb.RandomResizedCrop(96, scale=(0.3, 1.0), interpolation=area), fb.HFlip()]
        if crop is Crop.RANDOM_RESIZED
        else [fb.Resize((96, 96), fit=fb.Fit.CONTAIN, interpolation=area)]
    )
    p = fb.Pipeline(
        fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=8, seed=2),
        fb.Image(resize_on=resize, dct_scaling=False),
    ).transform(*ops)
    it = p.to_torch("cuda:0").steps()
    _, b = next(it)
    it.close()
    assert b["failures"] == 0
    flips = np.asarray(b["flip"]) if "flip" in b else np.zeros(8, bool)
    for j, r in enumerate(np.asarray(b["row"])):
        box = tuple(float(v) for v in np.asarray(b["crop"])[j])
        src = np.asarray(PIL.open(rows[r]["image"]).convert("RGB"))
        ref = _area(src, box, 96, crop is Crop.NONE)
        if flips[j]:
            ref = ref[:, ::-1]
        got = b["image"][j].permute(1, 2, 0).cpu().numpy().astype(np.float64)
        # Outputs are rounded: compare with the rounded reference.
        d = np.abs(got - np.rint(ref))
        assert d.mean() < 0.01 and d.max() <= 1, (resize, crop, j, d.mean(), d.max())
