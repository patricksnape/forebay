"""Image transcodes in a prime: every format the image lanes read, and a JPEG source's chroma subsampling kept."""

import io
import os

import numpy as np
import pytest
from PIL import Image, JpegImagePlugin, features

import forebay
from forebay import _forebay


def _colour(seed: int, size=(96, 128)) -> np.ndarray:
    """Saturated colour detail at full resolution: what 4:2:0 chroma loses."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 256, (size[0] // 2, size[1] // 2, 3), np.uint8)
    return np.repeat(np.repeat(a, 2, 0), 2, 1)


def _pixels(data: bytes) -> np.ndarray:
    b, w, h, c, _ = _forebay.decode_image(data, False)
    return np.frombuffer(b, np.uint8).reshape(h, w, c).astype(np.float64)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(255.0**2 / max(np.mean((a - b) ** 2), 1e-12)))


def _encoded(a: np.ndarray, fmt: str, **kw) -> bytes:
    out = io.BytesIO()
    Image.fromarray(a).save(out, fmt, **kw)
    return out.getvalue()


@pytest.mark.parametrize("subsampling", [0, 2])  # (Pillow: 0 is 4:4:4, 2 is 4:2:0)
def test_a_transcoded_jpeg_keeps_its_sources_chroma_subsampling(subsampling):
    src = _encoded(_colour(0), "JPEG", quality=98, subsampling=subsampling)
    out, _, _ = _forebay.transcode_image(src, False, None, "jpeg", quality=95)
    assert JpegImagePlugin.get_sampling(Image.open(io.BytesIO(out))) == subsampling
    if (
        subsampling == 0
    ):  # (a 4:4:4 source keeps its full-resolution colour: 4:2:0 would lose it, under 30 dB)
        ref, _, _ = _forebay.transcode_image(src, False, None, "png")
        assert _psnr(_pixels(out), _pixels(ref)) > 30.0


@pytest.mark.skipif(not features.check("avif"), reason="Pillow without AVIF")
def test_a_prime_transcodes_avif_images(tmp_path):
    paths = []
    for i in range(4):
        p = tmp_path / f"{i}.avif"
        p.write_bytes(_encoded(_colour(i), "AVIF", quality=90))
        paths.append(str(p))
    os.makedirs(tmp_path / "ds")
    forebay.index.table(
        str(tmp_path / "ds"), {"image": paths}, file_columns={"image": forebay.index.File()}
    )
    rep = forebay.prime(
        forebay.Dataset(str(tmp_path / "ds")),
        str(tmp_path / "out"),
        verify=4,
        transcode={"image": forebay.writer.Image(forebay.Codec.PNG)},
    )
    assert rep.verify["image"]["ok"], rep.verify
    # (the primed pixels are the source's, decoded as the image lanes decode it)
    lane = forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset(str(tmp_path / "ds")), global_batch_size=4, shuffle=forebay.Shuffle.NONE
        ),
        forebay.Image(),
    )
    primed = forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset(rep.dataset_dir), global_batch_size=4, shuffle=forebay.Shuffle.NONE
        ),
        forebay.Image(),
    )
    (_, a), (_, b) = next(iter(lane.to_numpy())), next(iter(primed.to_numpy()))
    src = forebay.source_rows(primed)
    for r, x in zip(np.asarray(b["row"]).tolist(), np.asarray(b["image"])):
        assert np.array_equal(x, np.asarray(a["image"])[int(src[r])])
