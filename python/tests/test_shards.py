"""forebay.index._shards: tar members grouped by key, manifest offsets point at the bytes."""

import io
import os
import tarfile


def test_index_tar(tmp_path):
    from forebay import _table
    from forebay._manifest import read_rows as _read_rows
    import forebay as fb

    data = {}
    with tarfile.open(tmp_path / "a.tar", "w") as tf:
        for i in range(5):
            for ext, b in (
                ("jpg", os.urandom(100 + i)),
                ("cls", str(i % 3).encode()),
                ("seg.png", b"p" * i),
                ("txt", f"caption {i}".encode()),
            ):
                if ext == "seg.png" and i == 2:
                    # A sample without this member.
                    continue
                ti = tarfile.TarInfo(f"d/k{i}.{ext}")
                ti.size = len(b)
                tf.addfile(ti, io.BytesIO(b))
                data[(f"d/k{i}", ext)] = b
    out = fb.index.shards(str(tmp_path), str(tmp_path)).manifest_path
    rows = {k: _table.tolist(v) for k, v in _read_rows(out).items()}
    objs = _table.read(os.path.join(out, "objects.arrow"))["path"]
    # The manifest is standard Arrow: pyarrow, where installed, reads it the same.
    try:
        import pyarrow.ipc as ipc

        import zipfile

        import pyarrow as pa

        member = zipfile.ZipFile(out).read("objects.arrow")
        assert ipc.open_file(pa.py_buffer(member)).read_all().column("path").to_pylist() == objs
    except ImportError:
        pass
    assert rows["key"] == [f"d/k{i}" for i in range(5)] and set(rows["shard"]) == {rows["shard"][0]}
    # (a path that opens: `objects` holds it without a leading slash)
    assert os.path.samefile(rows["shard"][0], tmp_path / "a.tar")
    assert rows["source"] == [f"{rows['shard'][0]}#d/k{i}" for i in range(5)]
    assert rows["label"] == [0, 1, 2, 0, 1] and rows["txt"][3] == "caption 3"
    assert objs[0].endswith("a.tar")
    raw = (tmp_path / "a.tar").read_bytes()
    for i in range(5):
        o, ln = rows["image_offset"][i], rows["image_len"][i]
        assert raw[o : o + ln] == data[(f"d/k{i}", "jpg")]
    assert rows["seg.png_len"][2] == 0 and rows["seg.png_len"][4] == 4


def test_the_same_key_in_two_shards_is_two_samples(tmp_path):
    """WebDataset repeats keys across shards: each shard's `0001` is its own sample, with its own
    image and label, and `source` names the shard."""
    import numpy as np
    from PIL import Image

    import forebay as fb
    from forebay import _table
    from forebay._manifest import read_rows as _read_rows

    imgs = {}
    for shard, lab in (("a", 0), ("b", 1)):
        b = io.BytesIO()
        Image.fromarray(np.full((8, 8, 3), 40 + 100 * lab, np.uint8)).save(b, "JPEG")
        imgs[shard] = b.getvalue()
        with tarfile.open(tmp_path / f"{shard}.tar", "w") as tf:
            for ext, data in (("jpg", imgs[shard]), ("cls", str(lab).encode())):
                ti = tarfile.TarInfo(f"0001.{ext}")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    out = fb.index.shards(str(tmp_path), str(tmp_path)).manifest_path
    rows = {k: _table.tolist(v) for k, v in _read_rows(out).items()}
    assert rows["key"] == ["0001", "0001"] and rows["label"] == [0, 1]
    assert len(set(rows["source"])) == 2 and all(s.endswith("#0001") for s in rows["source"])
    raw = {s: (tmp_path / f"{s}.tar").read_bytes() for s in ("a", "b")}
    for i, s in enumerate(("a", "b")):
        o, ln = rows["image_offset"][i], rows["image_len"][i]
        assert raw[s][o : o + ln] == imgs[s]


def test_a_sample_with_two_image_extensions_is_named(tmp_path):
    """An image and a PNG mask under one key are two fields: the index asks which is the image."""
    import pytest

    import forebay as fb

    with tarfile.open(tmp_path / "a.tar", "w") as tf:
        for i in range(3):
            for ext in ("jpg", "png") if i == 1 else ("jpg",):
                b = os.urandom(50)
                ti = tarfile.TarInfo(f"k{i}.{ext}")
                ti.size = len(b)
                tf.addfile(ti, io.BytesIO(b))
    with pytest.raises(ValueError, match=r"sample 'k1' has \['jpg', 'png'\].*image_ext=\('jpg',\)"):
        fb.index.shards(str(tmp_path), str(tmp_path))
    out = fb.index.shards(str(tmp_path), str(tmp_path), image_ext=("jpg",))
    assert {"image", "png"} <= set(out.columns)


def test_the_manifest_goes_beside_the_shards_or_elsewhere(tmp_path):
    """The output comes first, as in every indexer; the shards' own directory keeps it there."""
    import forebay as fb

    shards = tmp_path / "shards"
    shards.mkdir()
    with tarfile.open(shards / "0.tar", "w") as t:
        info = tarfile.TarInfo("a.cls")
        info.size = 1
        t.addfile(info, io.BytesIO(b"3"))
        info = tarfile.TarInfo("a.bin")
        info.size = 2
        t.addfile(info, io.BytesIO(b"xy"))
    inside = fb.index.shards(shards, shards)
    assert inside.dataset.dataset_dir == str(shards) and (shards / "_forebay").is_dir()
    apart = fb.index.shards(tmp_path / "ds", shards)
    assert apart.dataset.dataset_dir == str(tmp_path / "ds") and (tmp_path / "ds/_forebay").is_dir()
    assert fb.row_keys(inside.dataset) == fb.row_keys(apart.dataset)
