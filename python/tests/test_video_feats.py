"""A time-indexed tensor column (fb.Tensor(rate=)) beside fb.Video under fb.Clips: each clip gets
the rows of its own window (speech-driven video: precomputed audio embeddings per clip). CPU decode;
the GPU path too when there is one."""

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
    media, feats, texts = [], [], []
    for i in range(2):
        v = d / f"{i}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=duration=3:size=64x48:rate=10,hue=h={60 * i}",
                "-c:v",
                "libx264",
                "-g",
                "5",
                "-pix_fmt",
                "yuv420p",
                str(v),
            ],
            check=True,
        )
        f = d / f"{i}.feat"
        t = np.arange(T, dtype=np.float32)
        f.write_bytes(
            np.stack([t, t + 1000 * (i + 1)], 1).tobytes()
        )  # row t: (t, t + 1000 (i + 1))
        tx = d / f"{i}.text"
        tx.write_bytes(
            np.full((5 + 3 * i, 4), i + 1, np.float32).tobytes()
        )  # (a text embedding: 5 or 8 rows)
        media.append(str(v))
        feats.append(str(f))
        texts.append(str(tx))
    out = str(d / "ds")
    os.makedirs(out)
    fb.index.table(
        out,
        {"media": media, "feat": feats, "text": texts, "label": [0, 1]},
        file_columns={"media": fb.index.File(), "feat": fb.index.File(), "text": fb.index.File()},
    )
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
    pipe = fb.Pipeline(
        fb.Plan(ds, global_batch_size=4, seed=0, units=fb.Clips(frames=8, fps=8)),
        fb.Video(),
        fb.Tensor("feat", dtype=fb.DType.FLOAT32, shape=(2,), rate=RATE),
    ).transform(fb.Resize((32, 32)))
    seen = []
    it = iter(pipe.to_numpy())
    for _, (_, b) in zip(range(4), it):
        assert b["video"].shape == (4, 8, 3, 32, 32)
        _check(b, seen)
    it.close()
    assert len(set(seen)) > 3  # (random clip starts: different windows)


@pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA GPU",
)
def test_clip_gets_its_feature_window_on_the_gpu(ds):
    pipe = fb.Pipeline(
        fb.Plan(ds, global_batch_size=4, seed=0, units=fb.Clips(frames=8, fps=8)),
        fb.Video(),
        fb.Tensor("feat", dtype=fb.DType.FLOAT32, shape=(2,), rate=RATE),
    ).transform(fb.Resize((32, 32)))
    it = iter(pipe.to_torch("cuda:0"))
    _, b = next(it)
    seen = []
    _check({k: (v.cpu().numpy() if hasattr(v, "cpu") else v) for k, v in b.items()}, seen)
    it.close()


def test_feature_window_needs_a_known_span_and_a_shape(ds):
    plan = fb.Plan(ds, global_batch_size=4, units=fb.Clips(frames=8, fps=8))
    with pytest.raises(ValueError, match="positive"):
        fb.Tensor("feat", dtype=fb.DType.FLOAT32, shape=(2,), rate=0)
    with pytest.raises(ValueError, match="shape"):
        fb.Pipeline(plan, fb.Video(), fb.Tensor("feat", dtype=fb.DType.FLOAT32))
    with pytest.raises(ValueError, match="both read column 'feat'"):
        fb.Pipeline(
            plan,
            fb.Video(),
            fb.Tensor("feat", dtype=fb.DType.FLOAT32, shape=(2,), rate=20),
            fb.Tensor("feat", dtype=fb.DType.FLOAT32, shape=(8, 2), name="whole"),
        )
    with pytest.raises(ValueError, match="seconds="):
        fb.Pipeline(
            fb.Plan(ds, global_batch_size=4, units=fb.Clips(frames=8, stride=2)),
            fb.Video(),
            fb.Tensor("feat", dtype=fb.DType.FLOAT32, shape=(2,), rate=20),
        ).transform(fb.Resize((224, 224)))


def test_a_primed_copy_delivers_the_same_windows(ds, tmp_path):
    """Priming carries the feature column (copied as it is), so the primed dataset's clips get the
    same rows."""
    from forebay.priming import _read_columns

    pipe = fb.Pipeline(
        fb.Plan(ds, global_batch_size=4, seed=0, units=fb.Clips(frames=8, fps=8)),
        fb.Video(),
        fb.Tensor("feat", dtype=fb.DType.FLOAT32, shape=(2,), rate=RATE),
    ).transform(fb.Resize((32, 32)))
    assert _read_columns(pipe) == ["media", "feat"]
    out = str(tmp_path / "primed")
    fb.prime(ds, out, columns=_read_columns(pipe), group_rows=1)
    primed = fb.Pipeline(
        fb.Plan(fb.Dataset(out), global_batch_size=4, seed=0, units=fb.Clips(frames=8, fps=8)),
        fb.Video(),
        fb.Tensor("feat", dtype=fb.DType.FLOAT32, shape=(2,), rate=RATE),
    ).transform(fb.Resize((32, 32)))
    a, b = iter(pipe.to_numpy()), iter(primed.to_numpy())
    (_, x), (_, y) = next(a), next(b)
    a.close()
    b.close()
    assert np.array_equal(np.asarray(x["start"]), np.asarray(y["start"]))
    assert np.array_equal(np.asarray(x["feat"]), np.asarray(y["feat"]))


def test_several_columns_and_a_whole_row_tensor(ds, tmp_path):
    """A window column and a whole-row column together: the whole row is the video's tensor from its
    start."""
    pipe = fb.Pipeline(
        fb.Plan(ds, global_batch_size=4, seed=0, units=fb.Clips(frames=8, fps=8)),
        fb.Video(),
        fb.Tensor("feat", dtype=fb.DType.FLOAT32, shape=(2,), rate=RATE),
        fb.Tensor("text", dtype=fb.DType.FLOAT32, shape=(16, 4)),
    ).transform(fb.Resize((32, 32)))
    it = iter(pipe.to_numpy())
    _, b = next(it)
    it.close()
    seen = []
    _check(b, seen)
    text, n = np.asarray(b["text"]), np.asarray(b["text_len"])
    assert text.shape == (4, 16, 4)
    for j, row in enumerate(np.asarray(b["row"])):
        rows = 5 + 3 * int(row)
        assert n[j] == rows and (text[j, :rows] == int(row) + 1).all() and not text[j, rows:].any()
    # A shorter whole item (8 rows) is cut to its shape.
    p2 = fb.Pipeline(
        fb.Plan(ds, global_batch_size=4, seed=0, units=fb.Clips(frames=8, fps=8)),
        fb.Video(),
        fb.Tensor("feat", dtype=fb.DType.FLOAT32, shape=(8, 2)),
    ).transform(fb.Resize((32, 32)))
    it = iter(p2.to_numpy())
    _, b2 = next(it)
    it.close()
    assert np.asarray(b2["feat"]).shape == (4, 8, 2) and (np.asarray(b2["feat_len"]) == 8).all()
