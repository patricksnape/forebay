"""FBL lossless frames and forebay.trace (CUDA build of forebay; no GPU work needed)."""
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


def test_fbl_exact_and_png_reencode():
    w, h = 33, 17
    rgb = bytes((i * 37 + i // 7) % 256 for i in range(w * h * 3))
    e = fb.encode_fbl(rgb, w, h, level=3)
    assert e[:4] == b"FBL1"
    assert fb.decode_lossless(e) == (h, w, rgb)
    p = _png(w, h, rgb)
    assert fb.decode_lossless(p) == (h, w, rgb)
    assert fb.decode_lossless(fb.png_to_fbl(p, level=1)) == (h, w, rgb)
    with pytest.raises(Exception):
        fb.encode_fbl(rgb[:-1], w, h)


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
