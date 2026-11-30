"""A time-indexed tensor column after .video(): each clip gets the rows of its own window (speech-driven video:
precomputed audio embeddings per clip). CPU decode; the GPU path too when there is one."""
import os
import shutil
import subprocess

import numpy as np
import pytest

import forebay as fb
from forebay import _forebay

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

RATE, T = 20, 60  # feature rows per second; rows per video (3 s)


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    d = tmp_path_factory.mktemp("feats")
    media, feats = [], []
    for i in range(2):
        v = d / f"{i}.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"testsrc=duration=3:size=64x48:rate=10,hue=h={60 * i}", "-c:v", "libx264", "-g", "5",
                        "-pix_fmt", "yuv420p", str(v)], check=True)
        f = d / f"{i}.feat"
        t = np.arange(T, dtype=np.float32)
        f.write_bytes(np.stack([t, t + 1000 * (i + 1)], 1).tobytes())  # row t: (t, t + 1000 (i + 1))
        media.append(str(v))
        feats.append(str(f))
    out = str(d / "ds")
    os.makedirs(out)
    fb.index.table(out, {"media": media, "feat": feats, "label": [0, 1]},
                   files={"media": fb.index.File(), "feat": fb.index.File()})
    return fb.Dataset(out)


def _check(b, steps_seen):
    feat, n = np.asarray(b["feat"]), np.asarray(b["feat_len"])
    assert feat.shape == (4, RATE, 2) and feat.dtype == np.float32
    for j in range(4):
        start, row = float(np.asarray(b["start"])[j]), int(np.asarray(b["row"])[j])
        i0 = round(start * RATE)
        want = min(RATE, T - i0)
        assert n[j] == want, (start, n[j])
        assert np.array_equal(feat[j, :want, 0], np.arange(i0, i0 + want, dtype=np.float32))
        assert np.array_equal(feat[j, :want, 1], np.arange(i0, i0 + want) + 1000.0 * (row + 1))
        assert not feat[j, want:].any()  # (zero past the tensor's end)
        steps_seen.append(i0)


def test_clip_gets_its_feature_window_on_the_cpu(ds):
    pipe = fb.Pipeline(fb.Plan(ds, batch=4, seed=0)).video(frames=8, fps=8, size=(32, 32)).tensor(
        "feat", fb.DType.FLOAT32, (2,), rate=RATE)
    seen = []
    it = iter(pipe.to_numpy())
    for _, (_, b) in zip(range(4), it):
        assert b["video"].shape == (4, 8, 3, 32, 32)
        _check(b, seen)
    it.close()
    assert len(set(seen)) > 3  # (random clip starts: different windows)


@pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
                    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA GPU")
def test_clip_gets_its_feature_window_on_the_gpu(ds):
    pipe = fb.Pipeline(fb.Plan(ds, batch=4, seed=0)).video(frames=8, fps=8, size=(32, 32)).tensor(
        "feat", fb.DType.FLOAT32, (2,), rate=RATE)
    it = iter(pipe.to_torch("cuda:0"))
    _, b = next(it)
    seen = []
    _check({k: (v.cpu().numpy() if hasattr(v, "cpu") else v) for k, v in b.items()}, seen)
    it.close()


def test_feature_window_needs_rate_and_a_known_span(ds):
    v = fb.Pipeline(fb.Plan(ds, batch=4)).video(frames=8, fps=8)
    with pytest.raises(ValueError, match="rate="):
        v.tensor("feat", fb.DType.FLOAT32, (2,))
    with pytest.raises(ValueError, match="seconds="):
        fb.Pipeline(fb.Plan(ds, batch=4)).video(frames=8, stride=2).tensor("feat", fb.DType.FLOAT32, (2,), rate=20)


def test_a_primed_copy_delivers_the_same_windows(ds, tmp_path):
    """Priming carries the feature column (copied as it is), so the primed dataset's clips get the same rows."""
    from forebay.priming import _read_columns

    pipe = fb.Pipeline(fb.Plan(ds, batch=4, seed=0)).video(frames=8, fps=8, size=(32, 32)).tensor(
        "feat", fb.DType.FLOAT32, (2,), rate=RATE)
    assert _read_columns(pipe) == ["media", "feat"]
    out = str(tmp_path / "primed")
    fb.prime(ds, out, columns=_read_columns(pipe), group_rows=1)
    primed = fb.Pipeline(fb.Plan(fb.Dataset(out), batch=4, seed=0)).video(frames=8, fps=8, size=(32, 32)).tensor(
        "feat", fb.DType.FLOAT32, (2,), rate=RATE)
    a, b = iter(pipe.to_numpy()), iter(primed.to_numpy())
    (_, x), (_, y) = next(a), next(b)
    a.close()
    b.close()
    assert np.array_equal(np.asarray(x["start"]), np.asarray(y["start"]))
    assert np.array_equal(np.asarray(x["feat"]), np.asarray(y["feat"]))
