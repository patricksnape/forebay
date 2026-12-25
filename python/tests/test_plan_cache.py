"""The disk cache of a remote dataset's reads (forebay.tuning.IO(cache_mb=)).

Later epochs read the cached items from disk, a cache smaller than the dataset keeps what the plan
reads soonest, and the batches never change. Needs an S3-compatible store: FOREBAY_S3_ENDPOINT and
FOREBAY_S3_BUCKET (as the CI s3 job), with AWS_* keys."""

import io
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

import forebay

EP, BUCKET = os.environ.get("FOREBAY_S3_ENDPOINT"), os.environ.get("FOREBAY_S3_BUCKET")
pytestmark = pytest.mark.skipif(
    not (EP and BUCKET), reason="needs FOREBAY_S3_ENDPOINT and FOREBAY_S3_BUCKET"
)


def _jpeg(i):
    b = io.BytesIO()
    Image.fromarray(np.random.default_rng(i).integers(0, 255, (48, 64, 3), np.uint8)).save(
        b, "JPEG", quality=90
    )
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


def _remove(uri):
    """Delete every object under `uri`: a fixture's dataset leaves the bucket as it found it."""
    from forebay import _table

    for rel, _ in _table.listing(uri, endpoint=EP):
        _table.delete(f"{uri}/{rel}", endpoint=EP)


@pytest.fixture(scope="module")
def remote():
    uri = f"s3://{BUCKET}/disk-cache-{uuid.uuid4().hex[:8]}"
    imgs = [_jpeg(i) for i in range(120)]
    tens = [np.full(64, i, np.float32).tobytes() for i in range(120)]
    forebay.writer.write(
        uri,
        {
            "image": forebay.writer.Blob(),
            "t": forebay.writer.Blob(),
            "audio": forebay.writer.Blob(),
            "duration": np.float64,
            "label": np.int64,
        },
        [
            {
                "image": imgs,
                "t": tens,
                "audio": [_wav(i) for i in range(120)],
                "duration": [0.25] * 120,
                "label": np.arange(120),
            }
        ],
        endpoint=EP,
    )
    yield uri, sum(len(b) for b in imgs)
    _remove(uri)


LANES = {
    "image": lambda p: forebay.Pipeline(p, forebay.Image()).transform(
        forebay.RandomResizedCrop(32)
    ),
    "tensor": lambda p: forebay.Pipeline(
        p, forebay.Tensor("t", dtype=forebay.DType.FLOAT32, shape=(64,))
    ),
    "audio": lambda p: forebay.Pipeline(
        replace(p, units=forebay.Spans(seconds=0.25)), forebay.Audio(rate=16000)
    ),
    "python": lambda p: forebay.Pipeline(
        p,
        forebay.Python(
            lambda s: {"n": np.frombuffer(s["t"], np.float32)[:1].copy()}, columns=["t"]
        ),
    ),
}
OUT = {"image": "image", "tensor": "t", "audio": "audio", "python": "n"}


def _epochs(uri, tuning, n=3, lane="image", window=None):
    plan = forebay.Plan(
        forebay.Dataset(uri, endpoint=EP),
        global_batch_size=20,
        seed=0,
        shuffle=window or forebay.Shuffle.GLOBAL,
    )
    pipe = LANES[lane](plan).tuned(tuning)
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
    cached, fetched = _epochs(
        uri, forebay.Tuning(io=forebay.tuning.IO(cache_mb=64, cache_dir=str(tmp_path))), lane=lane
    )
    assert all(np.array_equal(a, b) for a, b in zip(plain, cached))
    assert fetched[1] == fetched[2] == 0.0


@pytest.mark.parametrize("lane", ["image", "tensor"])
def test_window_plans_read_later_epochs_from_disk(remote, tmp_path, lane):
    uri, _ = remote
    w = forebay.StorageWindow(reuse=1, pool_mb=8, block_mb=1)
    plain, _ = _epochs(uri, forebay.Tuning(), lane=lane, window=w)
    cached, fetched = _epochs(
        uri,
        forebay.Tuning(io=forebay.tuning.IO(cache_mb=64, cache_dir=str(tmp_path))),
        lane=lane,
        window=w,
    )
    assert all(np.array_equal(a, b) for a, b in zip(plain, cached))
    assert fetched[1] == fetched[2] == 0.0
    assert any(f.is_file() for f in tmp_path.rglob("*-*-*"))


def test_prefetch_fills_the_cache_while_the_lane_waits(remote, tmp_path):
    """A consumer that waits leaves the store idle: the plan's next items are fetched meanwhile.

    They go into the cache, well past what the lane reads ahead itself (a few steps of 4 items)."""
    uri, _ = remote

    def entries(prefetch):
        d = tmp_path / str(prefetch)
        t = forebay.Tuning(
            io=forebay.tuning.IO(cache_mb=64, cache_dir=str(d), cache_prefetch=prefetch)
        )
        p = LANES["tensor"](
            forebay.Pipeline(
                forebay.Plan(forebay.Dataset(uri, endpoint=EP), global_batch_size=4, seed=0)
            )
        )
        p = p.tuned(t).to_numpy()
        it = iter(p.epoch(0))
        next(it)
        time.sleep(2)
        n = sum(1 for f in d.rglob("*-*-*") if f.is_file() and ".tmp" not in f.name)
        del it, p
        return n

    assert entries(False) < 120 == entries(True)


def test_a_cache_in_ram_serves_later_epochs(remote, tmp_path):
    uri, _ = remote
    plain, _ = _epochs(uri, forebay.Tuning(), lane="tensor")
    ram = forebay.Tuning(
        io=forebay.tuning.IO(
            cache_mb=64, cache_store=forebay.options.CacheStore.RAM, cache_dir=str(tmp_path)
        )
    )
    cached, fetched = _epochs(uri, ram, lane="tensor")
    assert all(np.array_equal(a, b) for a, b in zip(plain, cached))
    assert fetched[1] == fetched[2] == 0.0
    # Nothing on disk.
    assert not any(f.is_file() for f in tmp_path.rglob("*"))


@pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="GPU test")
def test_gpu_direct_reads_cached_tensors_into_the_batch_on_the_gpu(remote, tmp_path):
    """The tensor lane reads cached items with cuFile straight into the batch on the GPU.

    The batches are the same, and later epochs fetch nothing and take every item from the cache."""
    import torch

    uri, _ = remote

    def run(tuning, n=3):
        pipe = LANES["tensor"](
            forebay.Pipeline(
                forebay.Plan(forebay.Dataset(uri, endpoint=EP), global_batch_size=20, seed=0)
            )
        )
        pipe = pipe.tuned(tuning)
        out, io_ = [], []
        for e in range(n):
            p = pipe.to_torch("cuda:0")
            out += [b["t"].cpu().numpy().copy() for _, b in p.epoch(e)]
            io_.append(p.stats()["io"][0])
        return out, io_

    plain, _ = run(forebay.Tuning())
    gds = forebay.Tuning(
        io=forebay.tuning.IO(
            cache_mb=64,
            cache_store=forebay.options.CacheStore.GPU_DIRECT,
            cache_dir=str(tmp_path),
            cache_prefetch=False,
        )
    )
    cached, io_ = run(gds)
    torch.cuda.synchronize()
    assert all(np.array_equal(a, b) for a, b in zip(plain, cached))
    assert all(" 0.0 MB" in s for s in io_[1:]), io_
    assert int(io_[2].split("cache hits ")[1].split(",")[0]) >= 120, io_


def test_later_epochs_read_from_disk(remote, tmp_path):
    uri, size = remote
    plain, _ = _epochs(uri, forebay.Tuning())
    cached, fetched = _epochs(
        uri, forebay.Tuning(io=forebay.tuning.IO(cache_mb=64, cache_dir=str(tmp_path)))
    )
    assert all(np.array_equal(a, b) for a, b in zip(plain, cached))
    assert fetched[1] == fetched[2] == 0.0
    # A later run finds the cache.
    _, again = _epochs(
        uri, forebay.Tuning(io=forebay.tuning.IO(cache_mb=64, cache_dir=str(tmp_path))), 1
    )
    assert again[0] == 0.0


def test_a_small_cache_holds_part_of_the_dataset(remote, tmp_path):
    uri, size = remote
    half = forebay.Tuning(io=forebay.tuning.IO(cache_mb=size / 2 / 2**20, cache_dir=str(tmp_path)))
    pipe = LANES["image"](
        forebay.Pipeline(
            forebay.Plan(forebay.Dataset(uri, endpoint=EP), global_batch_size=20, seed=0)
        )
    ).tuned(half)
    for e in range(3):
        p = pipe.to_numpy()
        for _ in p.epoch(e):
            pass
    io_ = p.stats()["io"][0]
    reads, hits = int(io_.split(" reads")[0]), int(io_.split("cache hits ")[1].split(",")[0])
    # Half the dataset fits, yet over half the reads hit the disk: a merged read's extra items are
    # kept when the plan reads them soon. The files stay within the cap.
    assert hits > 0.3 * reads
    held = sum(f.stat().st_size for f in tmp_path.rglob("*") if f.is_file())
    assert held <= size / 2


@pytest.fixture(scope="module")
def remote_video(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    d = tmp_path_factory.mktemp("vids")
    paths = []
    for i in range(6):
        p = str(d / f"{i}.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=duration=4:size=96x80:rate=16",
                "-c:v",
                "libx264",
                "-g",
                "16",
                "-pix_fmt",
                "yuv420p",
                p,
            ],
            check=True,
        )
        paths.append(p)
    uri = f"s3://{BUCKET}/disk-cache-video-{uuid.uuid4().hex[:8]}"
    forebay.ingest.video(uri, paths, endpoint=EP, seed=None)
    yield uri
    _remove(uri)


def test_video_reads_later_epochs_from_disk(remote_video, tmp_path):
    """Clips differ from epoch to epoch, so video keeps the pieces of each video its clips read.

    Once every video's clips have been read, the pieces they need are on disk."""

    def run(tuning, n=4):
        plan = forebay.Plan(
            forebay.Dataset(remote_video, endpoint=EP),
            global_batch_size=3,
            seed=0,
            units=forebay.Clips(frames=4),
        )
        pipe = (
            forebay.Pipeline(plan, forebay.Video())
            .transform(forebay.Resize((32, 32)))
            .tuned(tuning)
        )
        out, fetched = [], []
        for e in range(n):
            p = pipe.to_numpy()
            out += [np.asarray(b["video"]).copy() for _, b in p.epoch(e)]
            fetched.append(p.stats()["io"][0])
        return out, fetched

    plain, _ = run(forebay.Tuning())
    t = forebay.Tuning(io=forebay.tuning.IO(cache_mb=64, cache_dir=str(tmp_path)))
    cached, _ = run(t)
    assert all(np.array_equal(a, b) for a, b in zip(plain, cached))
    # (the 1 MiB pieces are whole videos here: a later run reads none from the store)
    _, again = run(t, 1)
    assert " 0.0 MB" in again[0], again


def test_resources_model_the_cache(remote, tmp_path):
    """Before a run: a remote pipeline without a cache is told which to add.

    With one, it is told the share of each later epoch the cache serves; tune's report carries the
    same suggestion."""
    uri, _ = remote

    def pipe(tuning):
        p = LANES["tensor"](
            forebay.Pipeline(
                forebay.Plan(forebay.Dataset(uri, endpoint=EP), global_batch_size=20, seed=0)
            )
        )
        return p.tuned(tuning).to_numpy()

    rep = pipe(forebay.Tuning(io=forebay.tuning.IO(cache_dir=str(tmp_path)))).resources()
    assert rep.remote and rep.epoch_bytes == 120 * 256
    assert rep.cache is not None and rep.cache.suggested and rep.cache.share == 1.0
    # A tensor lane on the CPU: files.
    assert rep.cache.store is forebay.options.CacheStore.DISK
    assert "cache_mb=" in str(rep)
    half = rep.epoch_bytes / 2 / 2**20
    rep = pipe(
        forebay.Tuning(io=forebay.tuning.IO(cache_mb=half, cache_dir=str(tmp_path)))
    ).resources()
    assert rep.cache is not None and not rep.cache.suggested and 0.4 < rep.cache.share < 0.6
    assert any(u.engine == "cache" and u.place is forebay.resources.Place.DISK for u in rep.uses)
    from forebay.tuning import _cache_notes

    assert _cache_notes(pipe(forebay.Tuning()), forebay.Tuning())
