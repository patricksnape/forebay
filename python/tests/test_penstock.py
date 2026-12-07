"""penstock, forebay's one-file manifest version: a stored ZIP with a marker first and aligned members."""
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

from forebay import _forebay


def _arrow(n=10000):
    t = pa.table({"label": np.arange(n, dtype=np.int64)})
    sink = pa.BufferOutputStream()
    with ipc.new_file(sink, t.schema, options=ipc.IpcWriteOptions(compression="zstd")) as w:
        w.write_table(t)
    return t, sink.getvalue().to_pybytes()


def test_a_penstock_is_a_zip_with_aligned_arrow_members(tmp_path):
    t, rows = _arrow()
    p = tmp_path / "v00000001.penstock"
    p.write_bytes(_forebay.penstock_encode([("rows.arrow", rows), ("meta.arrow", b"meta"), ("empty", b"")]))
    index = _forebay.penstock_index(str(p))
    assert [n for n, _, _ in index] == ["penstock", "rows.arrow", "meta.arrow", "empty"]
    assert index[0][1:] == (38, 11) and p.read_bytes()[38:49] == b"penstock 1\n"
    assert all(off % 64 == 0 for _, off, _ in index[1:])
    z = zipfile.ZipFile(p)  # any ZIP tool reads it
    assert z.testzip() is None and z.read("rows.arrow") == rows and z.read("meta.arrow") == b"meta"
    assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
    _, off, length = index[1]
    buf = pa.memory_map(str(p)).read_buffer()  # a member decodes from its byte range, without a copy
    assert ipc.open_file(buf.slice(off, length)).read_all().equals(t)


def test_other_zips_and_duplicate_names_are_refused(tmp_path):
    z = tmp_path / "plain.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("rows.arrow", b"x" * 1000)
    with pytest.raises(ValueError, match="not a penstock"):
        _forebay.penstock_index(str(z))
    with pytest.raises(RuntimeError, match="already used"):
        _forebay.penstock_encode([("a", b"1"), ("a", b"2")])
    with pytest.raises(FileNotFoundError):
        _forebay.penstock_index(str(tmp_path / "missing.penstock"))
