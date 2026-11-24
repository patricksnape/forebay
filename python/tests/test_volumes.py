"""Volume ingest (FBVI chunk grid + label index) and the patch planner, on synthetic volumes."""
import os
import shutil
import struct

import numpy as np
import pytest

from forebay import _forebay

needs_codec = pytest.mark.skipif(not hasattr(_forebay, "encode_blob"), reason="built without the engine")


def synth(shape=(40, 50, 37), seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(-1000, 1000, shape).astype(np.int16)
    lab = np.zeros(shape, np.uint8)
    lab[10:20, 5:30, 3:9] = 1
    lab[30:33, 40:45, 20:30] = 2
    return img, lab


@needs_codec
def test_encode_case_roundtrip():
    from forebay import decode_blob
    from forebay.tools.ingest_volumes import encode_case

    img, lab = synth()
    a, b, x = encode_case(img, lab, chunk=16)
    assert x[:4] == b"FBVI"
    _, code, *_ = struct.unpack_from("<IBBH", x, 4)
    C, D, H, W = struct.unpack_from("<4I", x, 12)
    cd, ch, cw, n = struct.unpack_from("<4I", x, 28)
    assert (code, C, D, H, W, cd) == (1, 1, 40, 50, 37, 16) and n == 3 * 4 * 3
    iend = np.frombuffer(x, "<u8", n, 44)
    lend = np.frombuffer(x, "<u8", n, 44 + 8 * n)
    assert iend[-1] == len(a) and lend[-1] == len(b)
    # Reassemble the volume from its chunks (d-h-w order, edge chunks their real size).
    out_i, out_l = np.zeros_like(img), np.zeros_like(lab)
    k = 0
    for z in range(0, D, 16):
        for y in range(0, H, 16):
            for w in range(0, W, 16):
                sl = (slice(z, z + 16), slice(y, y + 16), slice(w, w + 16))
                s0, s1 = (0 if k == 0 else iend[k - 1]), iend[k]
                t0, t1 = (0 if k == 0 else lend[k - 1]), lend[k]
                out_i[sl] = np.frombuffer(decode_blob(a[s0:s1]), np.int16).reshape(out_i[sl].shape)
                out_l[sl] = np.frombuffer(decode_blob(b[t0:t1]), np.uint8).reshape(out_l[sl].shape)
                k += 1
    assert np.array_equal(out_i, img) and np.array_equal(out_l, lab)
    # Class lists: sorted linear indices of each label value.
    at = 44 + 16 * n
    (K,) = struct.unpack_from("<I", x, at)
    at += 4
    assert K == 2
    for v in (1, 2):
        cnt, ln = struct.unpack_from("<QQ", x, at)
        at += 16
        idx = np.cumsum(np.frombuffer(decode_blob(x[at:at + ln]), "<u4"), dtype=np.uint64)
        at += ln
        assert cnt == (lab == v).sum() and np.array_equal(idx, np.flatnonzero(lab.reshape(-1) == v))


def _manifest_bin():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.environ.get("FOREBAY_MANIFEST_BIN"), shutil.which("forebay-manifest"),
              os.path.join(here, "..", "..", "target", "release", "forebay-manifest")):
        if p and os.path.exists(p):
            return p
    return None


@needs_codec
@pytest.mark.skipif(not hasattr(_forebay, "PatchPlanner"), reason="built without the engine")
def test_patch_planner(tmp_path, monkeypatch):
    pytest.importorskip("lance")
    exe = _manifest_bin()
    if exe is None:
        pytest.skip("forebay-manifest not built")
    monkeypatch.setenv("FOREBAY_MANIFEST_BIN", exe)
    from forebay.tools.ingest_volumes import ingest

    vols = [synth(seed=i) for i in range(3)]
    vols.append((vols[0][0][:, :, :20], np.zeros((40, 50, 20), np.uint8)))  # no foreground, thin
    uri = str(tmp_path / "vols")
    ingest(uri, [(im, lb, f"case{i}") for i, (im, lb) in enumerate(vols)], chunk=16)
    size = (24, 24, 24)
    p = _forebay.PatchPlanner(uri, 4, size, samples=3, pos=2.0, neg=1.0, seed=5)
    assert p.len == 4 and p.epoch_patches == 12
    assert p.volume(0)[:4] == ("int16", 1, (40, 50, 37), (16, 16, 16))
    sm, st = p.tables(9)
    rows = np.asarray(sm["row"])
    assert sorted(np.bincount(rows[:12], minlength=4).tolist()) == [3, 3, 3, 3]  # one epoch
    for r, c, cen, s in zip(rows, sm["class"], sm["centre"], sm["start"]):
        lab = vols[r][1]
        assert lab[tuple(cen)] == c  # the class drawn is the label at the centre
        for k in range(3):
            d = lab.shape[k]
            assert 0 <= s[k] and (s[k] + size[k] <= d or s[k] == 0)  # inside (or padded when smaller)
    assert all(c == 0 for r, c in zip(rows, sm["class"]) if r == 3)
    # Deterministic and resumable: the same tables from any start.
    sm2, _ = _forebay.PatchPlanner(uri, 4, size, samples=3, pos=2.0, neg=1.0, seed=5).tables(3, start=6)
    assert sm2["centre"] == sm["centre"][24:36]
    # Ratios: background centres only.
    sm3, _ = _forebay.PatchPlanner(uri, 4, size, samples=3, ratios=[1.0, 0.0, 0.0]).tables(3)
    assert set(sm3["class"]) == {0}
