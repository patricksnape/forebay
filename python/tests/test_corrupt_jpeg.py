"""Corrupt JPEGs among good ones: each one fails alone, on every decode path.

A JPEG whose header breaks off inside a Huffman table, or whose frame has no scan before the data ends, is one
failed sample: the decoder that met it decodes the images after it as before (same pixels, same sizes), so the
failures of an epoch are exactly its corrupt samples and the lane never stalls. Each check runs in a subprocess
with a time limit, so a stalled lane fails the test instead of hanging the suite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import forebay

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)

ROWS = 64
#: Corrupt rows and how: the header cut inside a Huffman table's counts, the header cut inside a table's values with
#: no marker after it (a frame with no scan), the entropy-coded data ended early after the scan header.
BAD = {5: "table", 13: "scanless", 29: "data", 41: "table", 50: "scanless"}


def _garbage(n: int) -> bytes:
    """`n` bytes no marker can start in: every 0xFF is followed by 0x00 (a stuffed byte)."""
    return (bytes(range(256)) * (n // 256 + 1))[:n]


def _segment(j: bytes, marker: int) -> int:
    """Offset of the first `marker` segment of JPEG `j` (its segments walked from SOI)."""
    i = 2
    while j[i + 1] != marker:
        i += 2 + int.from_bytes(j[i + 2 : i + 4], "big")
    return i


def _corrupt(j: bytes, how: str) -> bytes:
    if how == "table":
        at = _segment(j, 0xC4) + 4 + 1 + 3
    elif how == "scanless":
        at = _segment(j, 0xC4) + 4 + 17 + 2
    else:
        sos = _segment(j, 0xDA)
        at = sos + 2 + int.from_bytes(j[sos + 2 : sos + 4], "big") + 16
        # (an end marker 16 bytes into the entropy-coded data: every crop's decode reaches it; garbage alone
        # can decode without an error above the rows a crop needs)
        return j[:at] + b"\xff\xd9" + _garbage(max(len(j) - at, 1024))
    return j[:at] + _garbage(max(len(j) - at, 1024))


@pytest.fixture(scope="module")
def jpegs(tmp_path_factory: pytest.TempPathFactory) -> str:
    """64 solid-grey JPEGs (row i is 3 * i grey) of seven widths and five heights, labelled i; the rows of `BAD`
    corrupted."""
    d = tmp_path_factory.mktemp("jpegs")
    paths = []
    for i in range(ROWS):
        p = d / f"{i:02d}.jpg"
        Image.fromarray(np.full((40 + 16 * (i % 5), 48 + 16 * (i % 7), 3), 3 * i, np.uint8)).save(
            p, quality=95
        )
        if i in BAD:
            p.write_bytes(_corrupt(p.read_bytes(), BAD[i]))
        paths.append(str(p))
    forebay.index.table(
        str(d / "ds"),
        {"image": paths, "label": list(range(ROWS))},
        file_columns={"image": forebay.index.File()},
    )
    return str(d / "ds")


_CHECK = """
    import json, numpy as np, forebay
    plan = forebay.Plan(forebay.Dataset({ds!r}), global_batch_size=8, seed=1)
    tuning = forebay.Tuning(loader=forebay.tuning.Loader(threads={threads}))
    pipe = forebay.Pipeline(plan, forebay.Image(jpeg=forebay.Jpeg.{jpeg})).transform(forebay.RandomResizedCrop(16),
                                                                       forebay.HFlip())
    pipe = pipe.to_numpy(tuning=tuning) if {device!r} == "cpu" else pipe.to_torch("cuda:0", tuning=tuning)
    host = lambda v: v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)
    failures, wrong = [], []
    for e in range(3):
        n = 0
        for step, b in pipe.epoch(e):
            rows, img, label = np.asarray(b["row"]), host(b["image"]).astype(np.int16), host(b["label"])
            for i, r in enumerate(rows.tolist()):
                if r in {lenient!r}:
                    continue
                if r in {bad!r} or np.abs(img[i] - 3 * r).max() > 4 or int(label[i]) != r:
                    wrong.append((e, step, i, r))
            n += int(b["failures"])
        failures.append(n)
    print(json.dumps({{"failures": failures, "wrong": wrong[:5]}}))
"""


@pytest.mark.parametrize(
    ("device", "jpeg"),
    [
        ("cpu", "CPU"),
        pytest.param("cuda", "CPU", marks=gpu),
        pytest.param("cuda", "GPU", marks=gpu),
        pytest.param("cuda", "HARDWARE", marks=gpu),
    ],
)
@pytest.mark.parametrize("threads", [1, 3])
def test_each_corrupt_jpeg_fails_alone(jpegs: str, device: str, jpeg: str, threads: int) -> None:
    # (nvJPEG decodes entropy-coded data that ends early without an error, as missing data: on that path only the
    # broken headers fail, and the early-ended rows deliver what nvJPEG made of them)
    lenient = sorted(r for r, how in BAD.items() if how == "data") if jpeg == "GPU" else []
    bad = sorted(set(BAD) - set(lenient))
    code = _CHECK.format(
        ds=jpegs, threads=threads, jpeg=jpeg, device=device, bad=bad, lenient=lenient
    )
    r = subprocess.run(
        [sys.executable, "-W", "ignore::RuntimeWarning", "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["failures"] == [len(bad)] * 3, got
    assert got["wrong"] == [], got


def test_the_corruptions_are_the_ones_named(jpegs: str) -> None:
    """The fixture's cuts land where their names say: before the scan header, or after it."""
    d = Path(jpegs).parent
    for i, how in BAD.items():
        j = (d / f"{i:02d}.jpg").read_bytes()
        assert j[:2] == b"\xff\xd8"
        assert (b"\xff\xda" in j) == (how == "data"), how
