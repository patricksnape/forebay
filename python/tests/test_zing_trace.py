"""Zing lossless frames and forebay.trace (CUDA build of forebay; no GPU work needed)."""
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


def test_zing_exact_and_png_reencode():
    import forebay

    w, h = 33, 17
    rgb = bytes((i * 37 + i // 7) % 256 for i in range(w * h * 3))
    e = fb.encode_zing(rgb, w, h)
    assert e[:8] == struct.pack("<II", w | (2 << 30), h)  # Zing CLI header: 3 channels, 1 byte
    assert fb.decode_lossless(e, "zing") == (h, w, rgb)
    assert forebay.encode_zing(rgb, w, h, level=19) != e
    p = _png(w, h, rgb)
    assert fb.decode_lossless(p) == (h, w, rgb)
    assert fb.decode_lossless(fb.png_to_zing(p), format="zing") == (h, w, rgb)
    with pytest.raises(Exception):
        fb.encode_zing(rgb[:-1], w, h)
    with pytest.raises(ValueError):
        fb.decode_lossless(e, "fbl")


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
