"""Dataset.prune: delete old manifest versions and what only they used, keeping recent ones that a
job may still read."""

import datetime
import os

import numpy as np
from PIL import Image

import forebay
from forebay.tools import _manifest as M

NOW = datetime.timedelta(0)


def _source(tmp_path, n=6):
    paths = []
    for i in range(n):
        p = tmp_path / f"{i}.png"
        Image.fromarray(np.full((8, 8, 3), i * 20, np.uint8)).save(p)
        paths.append(str(p))
    src = str(tmp_path / "src")
    os.makedirs(src, exist_ok=True)
    forebay.index.table(
        src, {"image": paths, "source": paths}, file_columns={"image": forebay.index.File()}
    )
    return forebay.Dataset(src), paths


def test_prune_keeps_the_newest_and_recent_versions(tmp_path):
    ds, paths = _source(tmp_path)
    for _ in range(2):
        forebay.index.table(
            ds.dataset_dir,
            {"image": paths, "source": paths},
            file_columns={"image": forebay.index.File()},
        )
    man = ds.dataset_dir + "/_forebay"
    assert M.versions(man) == [1, 2, 3]
    assert (
        ds.prune() == []
    )  # (their successors were published moments ago: a job may still read them)
    listed = ds.prune(min_age=NOW, dry_run=True)
    assert [os.path.basename(u) for u, _ in listed] == [
        "v00000001.penstock",
        "v00000002.penstock",
        "v00000001.claim",
        "v00000002.claim",
    ]
    assert M.versions(man) == [1, 2, 3]  # (a dry run deletes nothing)
    assert ds.prune(min_age=NOW) == listed
    assert M.versions(man) == [3] and sorted(os.listdir(man)) == [
        "v00000003.claim",
        "v00000003.penstock",
    ]
    assert all(os.path.exists(p) for p in paths)  # (files indexed in place are never deleted)
    assert forebay.attributes(ds).rows == 6
    assert ds.prune(min_age=NOW, keep=1) == []


def test_prune_deletes_media_only_old_versions_used(tmp_path):
    ds, paths = _source(tmp_path)
    out = str(tmp_path / "primed")
    forebay.prime(ds, out, order=[0, 1, 2, 3, 4, 5])
    first = sorted(os.listdir(os.path.join(out, "data")))
    forebay.prime(ds, out, order=[5, 4, 3, 2, 1, 0])  # (another plan: new media files)
    primed = forebay.Dataset(out)
    second = sorted(set(os.listdir(os.path.join(out, "data"))) - set(first))
    assert first and second
    removed = {
        os.path.normpath(u) for u, _ in primed.prune(min_age=NOW)
    }  # (forebay's paths use '/' everywhere)
    assert {os.path.normpath(os.path.join(out, "data", f)) for f in first} <= removed
    assert sorted(os.listdir(os.path.join(out, "data"))) == second
    assert not os.path.exists(
        os.path.join(out, "_forebay", "prime")
    )  # (the finished prime's working files)
    assert all(os.path.exists(p) for p in paths)
    pipe = (
        forebay.Pipeline(
            forebay.Plan(primed, global_batch_size=6, shuffle=forebay.Shuffle.NONE), forebay.Image()
        )
        .transform(forebay.RandomResizedCrop(8), forebay.HFlip())
        .to_numpy()
    )
    _, b = next(iter(pipe.epoch(0)))
    assert b["failures"] == 0 and b["skipped"] == 0
