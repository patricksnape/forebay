"""Annotations on indexed datasets (forebay.index.files, forebay.index.shards): annotate, commit,
attributes, a plan filtered by them; http datasets refuse to annotate."""

import io
import os
import tarfile

import numpy as np
import pytest

pytest.importorskip("pyarrow")
import forebay as fb  # noqa: E402


def _files_dataset(tmp_path):

    img = tmp_path / "img"
    for c in ("cat", "dog"):
        (img / c).mkdir(parents=True)
        for i in range(6):
            (img / c / f"{c}{i}.jpg").write_bytes(b"\xff\xd8" + os.urandom(64) + b"\xff\xd9")
    root = str(tmp_path / "ds")
    os.makedirs(root)
    # Stand-in bytes, not images.
    with pytest.warns(UserWarning, match="no readable image header"):
        fb.index.files(root, str(img / "**" / "*.jpg"), fields_from_path=fb.index.PARENT)
    return fb.Dataset(root)


def _shards_dataset(tmp_path):

    d = tmp_path / "shards"
    d.mkdir()
    with tarfile.open(d / "a.tar", "w") as tf:
        for i in range(8):
            for ext, b in (("jpg", os.urandom(50)), ("cls", str(i % 2).encode())):
                ti = tarfile.TarInfo(f"s/k{i}.{ext}")
                ti.size = len(b)
                tf.addfile(ti, io.BytesIO(b))
    fb.index.shards(str(d), str(d))
    return fb.Dataset(str(d))


@pytest.mark.parametrize("make", [_files_dataset, _shards_dataset])
def test_annotate_manifest_dataset(tmp_path, make):
    ds = make(tmp_path)
    key, keys = fb.annotations.row_keys(ds)
    ann = fb.annotations.annotate(ds, "meta")
    ann.from_table(
        {
            key: keys,
            "quality": [float(i) / len(keys) for i in range(len(keys))],
            "split": ["train" if i % 3 else "held" for i in range(len(keys))],
        },
        on=key,
        columns={"quality": fb.annotations.Numeric(), "split": fb.annotations.Category()},
    )
    out = ann.commit()
    assert out.endswith("/_forebay/v00000002.penstock/annotations/meta/v1")
    a = fb.attributes(ds)
    assert "quality" in a and "split" in a
    assert np.allclose(a["quality"], [i / len(keys) for i in range(len(keys))])
    plan = fb.Plan(ds, global_batch_size=2, where="split == 'train' and quality > 0.2")
    view = (
        fb.Pipeline(plan, fb.Image())
        .transform(fb.RandomResizedCrop(32), fb.HFlip())
        .view(steps=4, columns=("split", "quality"))
    )
    train = a.names["split"].index("train")
    assert (view.samples["split"] == train).all() and (view.samples["quality"] > 0.2).all()
    # A second version.
    ann2 = fb.annotations.annotate(ds, "meta")
    ann2.from_table(
        {key: keys, "quality": [0.5] * len(keys)},
        on=key,
        columns={"quality": fb.annotations.Numeric()},
    )
    ann2.commit()
    assert fb.annotations.list_annotations(ds)["meta"] == [1, 2]
    assert np.allclose(fb.attributes(ds)["quality"], 0.5)


def test_http_refuses():
    with pytest.raises(ValueError, match="read-only"):
        fb.annotations.annotate(fb.Dataset("http://127.0.0.1:1/x"), "meta")
