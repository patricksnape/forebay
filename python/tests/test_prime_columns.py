"""prime_for primes only the blob columns its pipeline reads, so a skipped column does not sit
between rows."""

import io

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import writer


def test_prime_for_skips_unread_columns(tmp_path):
    rng = np.random.default_rng(0)
    jpgs, aux = [], []
    for _ in range(64):
        b = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (40, 48, 3), np.uint8)).save(b, "JPEG", quality=80)
        jpgs.append(b.getvalue())
        aux.append(rng.bytes(5000))
    src = str(tmp_path / "src")
    with writer.Writer(
        src,
        {"image": writer.Blob(), "aux": writer.Blob(), "label": np.int64},
        kinds={"image": forebay.kinds.Kind(forebay.Codec.JPEG)},
    ) as w:
        w.write({"image": jpgs, "aux": aux, "label": [i % 4 for i in range(64)]})

    pipe = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(src), global_batch_size=16, seed=0), forebay.Image()
    ).transform(forebay.RandomResizedCrop(32), forebay.HFlip())
    out = str(tmp_path / "prime")
    # Noise: under the 30 dB floor.
    rep = forebay.priming.prime_for(pipe, out, codec=forebay.Codec.JPEG, verify=0)
    assert rep.columns == ["image"]
    from forebay.tools import _manifest as M

    # A primed manifest is grouped: locations from its index.
    m = M.read_rows(forebay.Dataset(out).manifest_path())
    assert not [c for c in m if c.startswith("aux.")]
    off, ln = (np.asarray(m[f"image_{k}"], np.int64) for k in ("offset", "len"))
    order = np.argsort(off)
    gaps = off[order][1:] - (off[order][:-1] + ln[order][:-1])
    # Only Arrow's framing between rows: a global shuffle primes one row per record batch (a few
    # hundred bytes of metadata; the 5,000-byte aux column would show).
    assert gaps.max() < 1024
    step, b = next(iter(rep.pipeline.to_numpy()))
    assert b["image"].shape == (16, 3, 32, 32)


def test_order_by_a_column_is_a_spec_and_a_string_says_so(tmp_path):
    """Rows of one value are stored together, in the dataset's order within it."""
    schema = {"x": forebay.writer.Tensor(np.float32, (2,)), "scene": str}
    batch = {"x": np.ones((6, 2), np.float32), "scene": ["b", "a", "b", "a", "c", "b"]}
    ds = forebay.writer.write(tmp_path / "ds", schema, [batch]).dataset
    out = tmp_path / "out"
    forebay.prime(ds, out, order=forebay.priming.ByColumn("scene"))
    assert forebay.source_rows(forebay.Dataset(out)).tolist() == [1, 3, 0, 2, 5, 4]
    with pytest.raises(TypeError, match=r"pass forebay\.priming\.ByColumn\('scene'\)"):
        forebay.prime(ds, out, order="scene")
    with pytest.raises(ValueError, match="no column 'secne'"):
        forebay.prime(ds, out, order=forebay.priming.ByColumn("secne"))
