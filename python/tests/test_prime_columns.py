"""prime_for primes only the blob columns its pipeline reads, so a skipped column does not sit between rows."""

import io

import numpy as np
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
    rep = forebay.priming.prime_for(
        pipe, out, codec=forebay.Codec.JPEG, verify=0
    )  # (noise: under the 30 dB floor)
    assert rep.columns == ["image"]
    from forebay.tools import _manifest as M

    m = M.read_rows(
        forebay.Dataset(out).manifest_path()
    )  # (a primed manifest is grouped: locations from its index)
    assert not [c for c in m if c.startswith("aux.")]
    off, ln = (np.asarray(m[f"image_{k}"], np.int64) for k in ("offset", "len"))
    order = np.argsort(off)
    gaps = off[order][1:] - (off[order][:-1] + ln[order][:-1])
    # Nothing but Arrow's own framing between rows: a global shuffle primes one row per record batch, whose
    # metadata is a few hundred bytes (the aux column, 5,000 bytes a row, would show).
    assert gaps.max() < 1024
    step, b = next(iter(rep.pipeline.to_numpy()))
    assert b["image"].shape == (16, 3, 32, 32)
