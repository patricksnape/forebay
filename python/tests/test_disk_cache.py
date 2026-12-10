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


@pytest.fixture(scope="module")
def remote():
    uri = f"s3://{BUCKET}/disk-cache-{uuid.uuid4().hex[:8]}"
    imgs = [_jpeg(i) for i in range(120)]
    forebay.writer.write(uri, {"image": forebay.writer.Blob(), "label": np.int64},
                         [{"image": imgs, "label": np.arange(120)}], endpoint=EP)
    return uri, sum(len(b) for b in imgs)


def _epochs(uri, tuning, n=3):
    pipe = (forebay.Pipeline(forebay.Plan(forebay.Dataset(uri, endpoint=EP), batch=20, seed=0)).image()
            .transform(forebay.RandomResizedCrop(32)).tuned(tuning))
    out, fetched = [], []
    for e in range(n):
        p = pipe.to_numpy()
        out += [np.asarray(b["image"]).copy() for _, b in p.epoch(e)]
        io_ = p.stats()["io"][0]
        fetched.append(float(io_.split(" parts, ")[1].split(" MB")[0]))
    return out, fetched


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
    _, plain = _epochs(uri, forebay.Tuning())
    half = forebay.Tuning(io=forebay.tuning.IO(disk_cache_mb=size / 2 / 2**20, disk_cache_dir=str(tmp_path)))
    _, fetched = _epochs(uri, half)
    assert 0 < fetched[2] < 0.75 * plain[2]
