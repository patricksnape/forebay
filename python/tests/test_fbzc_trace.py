"""FBZC blobs and forebay.trace (CUDA build of forebay; no GPU work needed)."""
import json
import zlib
import struct

import pytest

import forebay._forebay as fb

pytestmark = pytest.mark.skipif(not fb.HAS_CUDA, reason="needs a CUDA build of forebay")


def _png(w, h, rgb):
    raw = b"".join(b"\x00" + rgb[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def test_fbzc_blobs_roundtrip_and_png_reencode():
    import numpy as np

    import forebay

    w, h = 33, 17
    rgb = bytes((i * 37 + i // 7) % 256 for i in range(w * h * 3))
    img = np.frombuffer(rgb, np.uint8).reshape(h, w, 3)
    e = forebay.encode_blob(img)
    assert e[:4] == b"FBZC" and e[5] == 2  # rgb8 filter chosen from the array
    assert fb.decode_lossless(e, "fbzc") == (h, w, rgb)
    assert forebay.decode_blob(e) == rgb
    flow = np.random.default_rng(0).standard_normal((9, 11, 2)).astype(np.float32)
    f = forebay.encode_blob(flow, chunk=64)
    assert f[5] == 1 and f[6] == 4  # shuffle by float32
    assert np.array_equal(np.frombuffer(forebay.decode_blob(f), np.float32).reshape(flow.shape), flow)
    p = _png(w, h, rgb)
    assert fb.decode_lossless(fb.png_to_fbzc(p), format="fbzc") == (h, w, rgb)
    with pytest.raises(ValueError):
        fb.decode_lossless(e, "zing")
    with pytest.raises(Exception):
        fb.encode_blob(rgb[:-1], "rgb8", 0, w, h)


def test_trace_context_manager(tmp_path):
    import time

    import forebay

    out = tmp_path / "t.json"
    with forebay.trace(out):
        t = time.monotonic_ns()
        fb.trace_record("test.span", t, t + 5000)
    t = time.monotonic_ns()
    fb.trace_record("outside", t, t + 1)  # not recording after the block
    ev = json.loads(out.read_text())["traceEvents"]
    names = [e["name"] for e in ev if e["ph"] == "X"]
    assert names == ["test.span"]
    assert any(e["ph"] == "M" and e["name"] == "thread_name" for e in ev)
