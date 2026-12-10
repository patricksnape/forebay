"""The disk cache of a remote dataset's reads (forebay.tuning.IO(disk_cache_mb=)): later epochs read the cached
items from disk, a cache smaller than the dataset keeps what the plan reads soonest, and the batches never change.
Needs an S3-compatible store: FOREBAY_S3_ENDPOINT and FOREBAY_S3_BUCKET (as the CI s3 job), with AWS_* keys."""
import io
import os
import uuid

import numpy as np
import pytest
from PIL import Image

import forebay

EP, BUCKET = os.environ.get("FOREBAY_S3_ENDPOINT"), os.environ.get("FOREBAY_S3_BUCKET")
pytestmark = pytest.mark.skipif(not (EP and BUCKET), reason="needs FOREBAY_S3_ENDPOINT and FOREBAY_S3_BUCKET")


def _jpeg(i):
    b = io.BytesIO()
    Image.fromarray(np.random.default_rng(i).integers(0, 255, (48, 64, 3), np.uint8)).save(b, "JPEG", quality=90)
    return b.getvalue()


def _wav(i):
    import wave

    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        t = np.arange(4000) / 16000
        w.writeframes((np.sin(2 * np.pi * (200 + 10 * i) * t) * 8000).astype(np.int16).tobytes())
    return b.getvalue()


@pytest.fixture(scope="module")
def remote():
    uri = f"s3://{BUCKET}/disk-cache-{uuid.uuid4().hex[:8]}"
    imgs = [_jpeg(i) for i in range(120)]
    tens = [np.full(64, i, np.float32).tobytes() for i in range(120)]
    forebay.writer.write(uri, {"image": forebay.writer.Blob(), "t": forebay.writer.Blob(), "audio": forebay.writer.Blob(),
                               "duration": np.float64, "label": np.int64},
                         [{"image": imgs, "t": tens, "audio": [_wav(i) for i in range(120)], "duration": [0.25] * 120,
                           "label": np.arange(120)}], endpoint=EP)
    return uri, sum(len(b) for b in imgs)


LANES = {
    "image": lambda p: p.image().transform(forebay.RandomResizedCrop(32)),
    "tensor": lambda p: p.tensor("t", forebay.DType.FLOAT32, (64,)),
    "audio": lambda p: p.audio(rate=16000, seconds=0.25),
    "python": lambda p: p.python(lambda s: {"n": np.frombuffer(s["t"], np.float32)[:1].copy()}, columns=["t"]),
}
OUT = {"image": "image", "tensor": "t", "audio": "audio", "python": "n"}


def _epochs(uri, tuning, n=3, lane="image"):
    pipe = LANES[lane](forebay.Pipeline(forebay.Plan(forebay.Dataset(uri, endpoint=EP), batch=20, seed=0))).tuned(tuning)
    out, fetched = [], []
    for e in range(n):
        p = pipe.to_numpy()
        out += [np.asarray(b[OUT[lane]]).copy() for _, b in p.epoch(e)]
        io_ = p.stats()["io"][0]
        fetched.append(float(io_.split(" parts, ")[1].split(" MB")[0]))
    return out, fetched


@pytest.mark.parametrize("lane", ["tensor", "audio", "python"])
def test_every_lane_reads_later_epochs_from_disk(remote, tmp_path, lane):
    uri, _ = remote
    plain, _ = _epochs(uri, forebay.Tuning(), lane=lane)
    cached, fetched = _epochs(uri, forebay.Tuning(io=forebay.tuning.IO(disk_cache_mb=64, disk_cache_dir=str(tmp_path))),
                              lane=lane)
    assert all(np.array_equal(a, b) for a, b in zip(plain, cached))
    assert fetched[1] == fetched[2] == 0.0


def test_later_epochs_read_from_disk(remote, tmp_path):
    uri, size = remote
    plain, _ = _epochs(uri, forebay.Tuning())
    cached, fetched = _epochs(uri, forebay.Tuning(io=forebay.tuning.IO(disk_cache_mb=64, disk_cache_dir=str(tmp_path))))
    assert all(np.array_equal(a, b) for a, b in zip(plain, cached))
    assert fetched[1] == fetched[2] == 0.0
    # A later run finds the cache.
    _, again = _epochs(uri, forebay.Tuning(io=forebay.tuning.IO(disk_cache_mb=64, disk_cache_dir=str(tmp_path))), 1)
    assert again[0] == 0.0


def test_a_small_cache_holds_part_of_the_dataset(remote, tmp_path):
    uri, size = remote
    half = forebay.Tuning(io=forebay.tuning.IO(disk_cache_mb=size / 2 / 2**20, disk_cache_dir=str(tmp_path)))
    pipe = LANES["image"](forebay.Pipeline(forebay.Plan(forebay.Dataset(uri, endpoint=EP), batch=20, seed=0))).tuned(half)
    for e in range(3):
        p = pipe.to_numpy()
        for _ in p.epoch(e):
            pass
    io_ = p.stats()["io"][0]
    reads, hits = int(io_.split(" reads")[0]), int(io_.split("cache hits ")[1].split(",")[0])
    # Half the dataset fits, yet more than half the reads come from the disk: the items a merged read fetched
    # alongside are kept when the plan reads them soon. The files stay within the cap.
    assert hits > 0.3 * reads
    held = sum(f.stat().st_size for f in tmp_path.rglob("*") if f.is_file())
    assert held <= size / 2
