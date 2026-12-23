"""Bad input to `forebay.index` and `forebay.ingest` is an error that names the file or the name."""

import gzip
import io
import json
import struct
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import index, ingest


RAW, U16 = index.TokenFormat.RAW, forebay.DType.UINT16


def _tar(path: Path, n: int = 3) -> bytes:
    with tarfile.open(path, "w") as t:
        for i in range(n):
            info = tarfile.TarInfo(f"{i}.bin")
            info.size = 700
            t.addfile(info, io.BytesIO(bytes([i + 1]) * 700))
    return path.read_bytes()


def _record(n: int = 4) -> bytes:
    return struct.pack("<Q", n) + bytes(4) + bytes(n) + bytes(4)


def _example(name: str) -> bytes:
    """A TFRecord of one tf.Example with the integer feature `name`."""

    def field(b: bytes, number: int = 1) -> bytes:
        return bytes([number << 3 | 2, len(b)]) + b

    ints = field(field(bytes([5])), 3)
    body = field(field(field(name.encode()) + field(ints, 2)))
    return struct.pack("<Q", len(body)) + bytes(4) + body + bytes(4)


#: (without the time in its header: it is part of a test's name)
GZIP = gzip.compress(b"{}\n", mtime=0)

#: (what is called with the output directory and the file, the file's name, its bytes, the message)
FILES: list[tuple[Callable[[Path, Path], object], str, bytes, str]] = [
    (lambda o, f: index.table(o, rows_path=f), "a.csv", b"", "cannot be read as CSV: it is empty"),
    (lambda o, f: index.table(o, rows_path=f), "a.csv", b"x,y\n", "the table has no rows"),
    (lambda o, f: index.table(o, rows_path=f), "a.csv", b"\xff\xfe\x00,\n", "read as CSV"),
    (lambda o, f: index.table(o, rows_path=f), "a.parquet", b"x,y\n1,2\n", "read as Parquet"),
    (lambda o, f: index.table(o, rows_path=f), "a.arrow", b"x,y\n1,2\n", "read as Arrow"),
    (lambda o, f: index.table(o, rows_path=f), "a.jsonl", b'{"x": 1}\n\n{"x"\n', "line 3: not"),
    (lambda o, f: index.table(o, rows_path=f), "a.jsonl", b"\n", "the table has no rows"),
    (lambda o, f: index.lines(o, [f], fields=["x"]), "a.jsonl", b'{"x": 1}\nx\n', "line 2: not"),
    (lambda o, f: index.lines(o, [f], fields=["x"]), "a.jsonl", b"[1]\n", "a JSON list, not an ob"),
    (lambda o, f: index.lines(o, [f]), "a.txt", b"\n\n", "no samples"),
    (lambda o, f: index.lines(o, [f]), "a.jsonl.gz", GZIP, "a gzip file.*ingest"),
    (lambda o, f: index.lines(o, [f]), "a.zst", b"\x28\xb5\x2f\xfdxx", "a Zstandard file"),
    (lambda o, f: index.lines(o, [f]), "a.parquet", b"PAR1\n", "a Parquet file, not lines"),
    (lambda o, f: index.lines(o, [f]), "a.txt", "a\n".encode("utf-16"), "a binary file or UTF-16"),
    (lambda o, f: index.table(o, rows_path=f), "a.csv", b"x,y,x\n1,2,3\n", "are named 'x'"),
    (lambda o, f: index.table(o, rows_path=f), "a.csv", b"x,y\n1,2\n1,2,3\n", "line 3 has 3 cells"),
    (lambda o, f: index.shards(o, f.parent), "a.tar", b"", "read as an uncompressed tar file"),
    (lambda o, f: index.shards(o, f.parent), "a.tar", b"junk" * 500, "uncompressed tar file"),
    (lambda o, f: index.shards(o, f.parent, pattern="*.zip"), "a.zip", b"junk", "as a zip file"),
    (lambda o, f: index.tfrecord(o, [f]), "a.tfrecord", b"", "no samples"),
    (lambda o, f: index.tfrecord(o, [f]), "a.tfrecord", _record()[:9], "inside the header"),
    (lambda o, f: index.tfrecord(o, [f]), "a.tfrecord", _record()[:-5], "past the end of the file"),
    (lambda o, f: index.tokens(o, [f], format=RAW, dtype=U16), "a.bin", b"", "no samples"),
    (lambda o, f: ingest.tensors(o, f), "a.safetensors", b"", "read as safetensors: it has 0"),
    (lambda o, f: ingest.tensors(o, f), "a.safetensors", b"x" * 99, "header ends past the end"),
    (lambda o, f: ingest.parquet(o, f, ["x"]), "a.parquet", b"x,y\n1,2\n", "read as Parquet"),
    (lambda o, f: ingest.video(o, f), "a.mp4", b"junk", "a.mp4"),
    (lambda o, f: ingest.tokenize(o, [f], _Words()), "a.jsonl", b'{"text": "a"}\n{', "line 2: not"),
    (lambda o, f: ingest.tokenize(o, [f], _Words()), "a.jsonl", b'{"t": "a"}\n', "no 'text' in"),
    (lambda o, f: ingest.tokenize(o, [f], _Words()), "a.jsonl.gz", b"{}\n", "read as text"),
    (lambda o, f: ingest.tokenize(o, [f], _Words()), "a.parquet", b"{}\n", "read as Parquet"),
    (lambda o, f: ingest.tokenize(o, [f], _Words()), "a.jsonl", b"\n", "no documents"),
    (lambda o, f: ingest.tokenize(o, [f], _Words()), "a.txt", b"", "no documents"),
    (lambda o, f: list(ingest.msd_cases(f.parent)), "dataset.json", b"{", "read as JSON"),
    (
        lambda o, f: list(ingest.msd_cases(f.parent, split="val")),
        "dataset.json",
        b'{"name": "x", "training": [], "test": []}',
        "no 'val' in .* .have 'training', 'test'",
    ),
]  # fmt: skip


class _Words:
    """A tokenizer of the one word a."""

    def to_str(self) -> str:
        return json.dumps(
            {
                "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
                "normalizer": None, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None,
                "decoder": None,
                "model": {"type": "WordLevel", "vocab": {"a": 0, "u": 1}, "unk_token": "u"},
            }
        )  # fmt: skip


@pytest.mark.parametrize(("call", "name", "data", "match"), FILES)
def test_a_bad_file_is_named(
    call: Callable[[Path, Path], object], name: str, data: bytes, match: str, tmp_path: Path
) -> None:
    if ".parquet" in name:
        pytest.importorskip("pyarrow")
    path = tmp_path / "in" / name
    path.parent.mkdir()
    path.write_bytes(data)
    with pytest.raises((ValueError, RuntimeError), match=match) as e:
        call(tmp_path / "out", path)
    if "no rows" not in match and "no samples" not in match:
        assert name in str(e.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("cut", [600, 512 + 1024 + 100, 512 + 1024 + 512 + 100, 2 * 1536 + 699])
def test_a_tar_cut_short_is_an_error(cut: int, tmp_path: Path) -> None:
    whole = _tar(tmp_path / "a.tar")
    assert index.shards(tmp_path / "ok", tmp_path).rows == 3
    (tmp_path / "a.tar").write_bytes(whole[:cut])
    with pytest.raises(ValueError, match=r"a\.tar: cannot be read as an uncompressed tar file"):
        index.shards(tmp_path / "out", tmp_path)


def test_a_tar_without_its_end_marker_is_read(tmp_path: Path) -> None:
    whole = _tar(tmp_path / "a.tar")
    (tmp_path / "a.tar").write_bytes(whole[: 3 * 1536])
    assert index.shards(tmp_path / "out", tmp_path).rows == 3


def test_a_damaged_header_in_a_tar_is_an_error(tmp_path: Path) -> None:
    whole = bytearray(_tar(tmp_path / "a.tar"))
    whole[1536 : 1536 + 512] = b"x" * 512
    (tmp_path / "a.tar").write_bytes(whole)
    with pytest.raises(ValueError, match="no member starts at byte 1536"):
        index.shards(tmp_path / "out", tmp_path)


def test_an_empty_zip_is_an_error(tmp_path: Path) -> None:
    zipfile.ZipFile(tmp_path / "a.zip", "w").close()
    with pytest.raises(ValueError, match="no samples"):
        index.shards(tmp_path / "out", tmp_path, pattern="*.zip")


def test_names_that_are_nowhere_are_errors(tmp_path: Path) -> None:
    lines = tmp_path / "a.jsonl"
    # A key of some lines only is missing in the others.
    lines.write_text('{"a": 1}\n{"b": 2}\n')
    assert index.lines(tmp_path / "ok", [lines], fields=["a", "b"]).rows == 2
    records = tmp_path / "a.tfrecord"
    records.write_bytes(_example("label") + _example("other"))
    assert index.tfrecord(tmp_path / "ok", [records], features={"other": index.Int("o")}).rows == 2
    np.save(tmp_path / "x.npy", np.zeros(3))
    one = index.table(tmp_path / "one", {"y": [1]}).dataset
    rows = {"y": [1, 2]}
    calls: list[tuple[Callable[[Path], object], str]] = [
        (lambda o: index.lines(o, [lines], fields=["a", "c"]), "no 'c' in any line .have 'a', 'b'"),
        (
            lambda o: index.tfrecord(o, [records], features={"lable": index.Int("l")}),
            "no 'lable' in any record .have 'label', 'other'",
        ),
        (lambda o: index.table(o, rows, scalars=["z"]), "scalars=.: no 'z' in the table .have 'y'"),
        (lambda o: index.table(o, rows, key="z"), "key=.: no 'z' in the table"),
        (lambda o: index.table(o, []), "the table has no rows"),
        (lambda o: index.union(o, [one, one], names=["a"]), "1 names for 2 datasets"),
        (lambda o: index.union(o, []), "the list is empty"),
    ]
    for call, match in calls:
        with pytest.raises(ValueError, match=match):
            call(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_tensor_names_and_cut_files(tmp_path: Path) -> None:
    head = json.dumps({"z": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    whole = struct.pack("<Q", len(head)) + head + bytes(8)
    path = tmp_path / "a.safetensors"
    path.write_bytes(whole)
    with pytest.raises(ValueError, match="no 'q' in .*have 'z'"):
        ingest.tensors(tmp_path / "out", path, keys=["q"])
    path.write_bytes(whole[:-1])
    with pytest.raises(ValueError, match="a.safetensors.*cut short, inside its tensor 'z'"):
        ingest.tensors(tmp_path / "out", path)


def test_parquet_columns(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pq.write_table(pa.table({"image": [b"x"], "n": [1]}), tmp_path / "0.parquet")
    pq.write_table(pa.table({"image": [b"x"]}), tmp_path / "1.parquet")
    pq.write_table(pa.table({"image": pa.array([], pa.binary())}), tmp_path / "2.parquet")
    first = tmp_path / "0.parquet"
    for call, match in (
        (lambda o: ingest.parquet(o, first, ["img"]), "no 'img' in .*0.parquet .have 'image', 'n'"),
        (lambda o: ingest.parquet(o, first, ["image"], key="k"), "key=.: no 'k'"),
        (lambda o: ingest.parquet(o, str(tmp_path / "[01].parquet"), ["image"]), "1.parquet"),
        (lambda o: ingest.parquet(o, tmp_path / "2.parquet", ["image"]), "no rows"),
        (lambda o: ingest.tokenize(o, first, _Words(), column="t"), "no 't' in .*0.parquet"),
    ):
        with pytest.raises(ValueError, match=match):
            call(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_later_parquet_file_with_another_column_is_an_error(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"x": [b"a"]}), tmp_path / "0.parquet")
    pq.write_table(pa.table({"x": [b"b"], "z": [1]}), tmp_path / "1.parquet")
    with pytest.raises(ValueError, match=r"columns of .*1\.parquet: no 'z' in .*0\.parquet"):
        ingest.parquet(tmp_path / "out", tmp_path / "*.parquet", ["x"])


@pytest.mark.parametrize(
    ("spec", "says"),
    [
        (index.Float("y"), r"holds integers\. Read it as forebay\.index\.Int\('y'\)"),
        (index.Bytes("y"), "holds integers"),
        (index.FloatList("y"), "holds integers"),
        (index.Str("y"), "holds integers"),
    ],
)
def test_a_feature_of_another_type_is_an_error(
    spec: index.Float | index.Bytes | index.FloatList | index.Str, says: str, tmp_path: Path
) -> None:
    (tmp_path / "a.tfrecord").write_bytes(_example("n"))
    with pytest.raises(ValueError, match=r"a\.tfrecord record 0: the feature 'n' " + says):
        index.tfrecord(tmp_path / "out", tmp_path / "*.tfrecord", features={"n": spec})
    ix = index.tfrecord(tmp_path / "out", tmp_path / "*.tfrecord", features={"n": index.Int("n")})
    source = str(ix.dataset[0]["source"])
    assert source.endswith("a.tfrecord#0") and Path(source.removesuffix("#0")).is_file()


def test_csv_text_that_no_number_gives_back_stays_text(tmp_path: Path) -> None:
    def read(name: str, text: str) -> dict[str, object]:
        (tmp_path / name).write_text(text, encoding="utf-8")
        ds = index.table(tmp_path / "ds" / name, rows_path=tmp_path / name).dataset
        return {c: [ds[i][c] for i in range(len(ds))] for c in ds[0] if c != "source"}

    # (with the byte order mark that Excel writes)
    got = read("a.CSV", "\ufeffid,n,f,big,e\n007,1,1.50,99999999999999999999,\n010,-2,1e3,1,\n")
    assert got == {
        "id": ["007", "010"],
        "n": [1, -2],
        "f": [1.5, 1000.0],
        "big": ["99999999999999999999", "1"],
        "e": [None, None],
    }
    assert read("b.tsv", "x\ty\n1_0\ta,b\n\n2\tc\n") == {"x": ["1_0", "2"], "y": ["a,b", "c"]}


def test_a_directory_in_a_table_of_files_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    with pytest.raises(IsADirectoryError, match="is a directory, where a file"):
        index.table(tmp_path / "o", {"f": [tmp_path / "d"]}, file_columns={"f": index.File()})


def test_a_table_names_its_rows_without_a_path(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"x")
    (tmp_path / "t.csv").write_text("f,y\na.bin,1\n,2\n  ,3\n")
    with pytest.warns(UserWarning, match=r"2 of 3 rows have no path in column 'f' \(rows 1, 2,"):
        index.table(
            tmp_path / "ds",
            rows_path=tmp_path / "t.csv",
            file_columns={"f": index.File()},
            root_dir=tmp_path,
        )
