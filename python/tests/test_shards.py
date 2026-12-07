"""forebay.tools.index_shards: tar members grouped by key, manifest offsets point at the bytes."""
import io
import os
import tarfile



def test_index_tar(tmp_path):
    from forebay import _table
    from forebay.tools._manifest import read_rows as _read_rows
    import forebay as fb

    data = {}
    with tarfile.open(tmp_path / "a.tar", "w") as tf:
        for i in range(5):
            for ext, b in (("jpg", os.urandom(100 + i)), ("cls", str(i % 3).encode()), ("seg.png", b"p" * i),
                           ("txt", f"caption {i}".encode())):
                if ext == "seg.png" and i == 2:
                    continue  # a sample without this member
                ti = tarfile.TarInfo(f"d/k{i}.{ext}")
                ti.size = len(b)
                tf.addfile(ti, io.BytesIO(b))
                data[(f"d/k{i}", ext)] = b
    out = fb.index.shards(str(tmp_path))
    rows = {k: _table.tolist(v) for k, v in _read_rows(out).items()}
    objs = _table.read(os.path.join(out, "objects.arrow"))["path"]
    try:  # (the manifest is standard Arrow: pyarrow, where installed, reads it the same)
        import pyarrow.ipc as ipc

        import zipfile

        import pyarrow as pa

        member = zipfile.ZipFile(out).read("objects.arrow")
        assert ipc.open_file(pa.py_buffer(member)).read_all().column("path").to_pylist() == objs
    except ImportError:
        pass
    assert rows["source"] == [f"d/k{i}" for i in range(5)]
    assert rows["label"] == [0, 1, 2, 0, 1] and rows["txt"][3] == "caption 3"
    assert objs[0].endswith("a.tar")
    raw = (tmp_path / "a.tar").read_bytes()
    for i in range(5):
        o, ln = rows["image.offset"][i], rows["image.len"][i]
        assert raw[o:o + ln] == data[(f"d/k{i}", "jpg")]
    assert rows["seg.png.len"][2] == 0 and rows["seg.png.len"][4] == 4
