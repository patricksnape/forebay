"""penstock, forebay's one-file manifest version: a stored ZIP with a marker first and aligned members."""

import zipfile

import numpy as np
import pytest

from forebay import _forebay, _table


def test_a_penstock_is_a_zip_with_aligned_arrow_members(tmp_path):
    rows = _table.encode({"label": np.arange(10000, dtype=np.int64)})
    p = tmp_path / "v00000001.penstock"
    p.write_bytes(
        _forebay.penstock_encode([("rows.arrow", rows), ("meta.arrow", b"meta"), ("empty", b"")])
    )
    index = _forebay.penstock_index(str(p))
    assert [n for n, _, _, _ in index] == ["penstock", "rows.arrow", "meta.arrow", "empty"]
    assert index[0][1:3] == (38, 11) and p.read_bytes()[38:49] == b"penstock 1\n"
    assert all(off % 64 == 0 for _, off, _, _ in index[1:])
    z = zipfile.ZipFile(p)  # any ZIP tool reads it
    assert {n: crc for n, _, _, crc in index} == {
        i.filename: i.CRC for i in z.infolist()
    }  # (the members' CRC-32)
    assert z.testzip() is None and z.read("rows.arrow") == rows and z.read("meta.arrow") == b"meta"
    assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
    assert list(_table.read(f"{p}/rows.arrow")["label"]) == list(
        range(10000)
    )  # (a path through the penstock)
    pa = pytest.importorskip("pyarrow")
    import pyarrow.ipc as ipc

    _, off, length, _ = index[1]
    buf = pa.memory_map(
        str(p)
    ).read_buffer()  # a member decodes from its byte range, without a copy
    assert ipc.open_file(buf.slice(off, length)).read_all()["label"].to_pylist() == list(
        range(10000)
    )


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
