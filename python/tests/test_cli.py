"""The `forebay` command: help that does no work, each subcommand against the Python function it
calls, and errors on one line."""

import argparse
import json
import re
import shutil
import struct
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import _cli, _manifest, _table, index, ingest

PAGE = Path(__file__).parents[2] / "docs" / "reference" / "cli.md"


def _leaves(p: argparse.ArgumentParser, path: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    subs = [a for a in p._actions if isinstance(a, argparse._SubParsersAction)]
    if not subs:
        yield path
    for a in subs:
        for name, q in a.choices.items():
            yield from _leaves(q, (*path, name))


LEAVES = list(_leaves(_cli.parser()))
GROUPS = [(), ("index",), ("ingest",), ("kernels",)]


def _exit(argv: list[str]) -> int:
    """The exit code, whether `main` returns it or argparse exits with it."""
    try:
        return _cli.main(argv)
    except SystemExit as e:
        return int(e.code or 0)


@pytest.mark.parametrize("command", [*GROUPS, *LEAVES], ids=" ".join)
def test_help(command: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> None:
    assert _exit([*command, "--help"]) == 0
    out, err = capsys.readouterr()
    assert out.startswith("usage: forebay") and "--traceback" in out and not err


@pytest.mark.parametrize("command", GROUPS, ids=" ".join)
def test_a_command_with_subcommands_prints_its_help(
    command: tuple[str, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    assert _exit(list(command)) == 0
    assert "COMMAND" in capsys.readouterr().out


def test_help_and_version_load_no_framework_and_start_nothing() -> None:
    code = (
        "import sys\nfrom forebay._cli import main\n"
        "for argv in (['calibrate', '--help'], ['kernels', 'bundle', '--help'], ['--version']):\n"
        "    try: main(argv)\n    except SystemExit as e: assert e.code == 0\n"
        "assert not {'torch', 'jax', 'triton', 'pyarrow'} & set(sys.modules)\n"
        "assert not {'forebay._calibrate', 'forebay.kernels.aot'} & set(sys.modules)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert f"forebay {forebay.__version__}" in r.stdout


def test_importing_forebay_does_not_load_the_command() -> None:
    code = "import sys, forebay; assert 'forebay._cli' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def _same(cli_dir: Path, python: index.Indexed) -> None:
    """The dataset at `cli_dir` has the columns and values of the one that Python made."""
    a = _manifest.current(str(cli_dir / "_forebay"))
    b = python.manifest_path
    assert sorted(_manifest.version_members(a)) == sorted(_manifest.version_members(b))
    x, y = _manifest.read_rows(a), _manifest.read_rows(b)
    assert list(x) == list(y)
    for c in x:
        # (Windows: a path keeps the separators it was given with)
        v, w = (str(_table.tolist(t[c])).replace("\\\\", "/") for t in (x, y))
        assert v == w, c


def _files(d: Path) -> None:
    for i, c in enumerate("bba"):
        (d / "in" / c).mkdir(parents=True, exist_ok=True)
        head = b"\xff\xd8\xff\xc0\x00\x11\x08" + struct.pack(">HH", 20, 30 + i) + b"\x03"
        (d / "in" / c / f"{i}.jpg").write_bytes(head + bytes([i]) * 20)


def _table_file(d: Path) -> None:
    _files(d)
    rows = [{"image": f"in/b/{i}.jpg", "y": i, "z": i * 2} for i in range(2)]
    (d / "t.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


def _shard(d: Path) -> None:
    import io
    import tarfile

    (d / "in").mkdir()
    with tarfile.open(d / "in" / "0.tar", "w") as t:
        for name, data in (("a.jpg", b"img"), ("a.cls", b"3"), ("a.npy2", b"other")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


def _tokens(d: Path) -> None:
    (d / "in").mkdir()
    np.save(d / "in" / "0.npy", np.arange(64, dtype=np.uint16))


def _lines(d: Path) -> None:
    (d / "in").mkdir()
    (d / "in" / "0.jsonl").write_text('header\n{"a": 1}\n{"a": 2}\n')


def _record(d: Path) -> None:
    def ld(n: int, b: bytes) -> bytes:
        return bytes([n << 3 | 2, len(b)]) + b

    def feature(key: str, value: bytes) -> bytes:
        return ld(1, ld(1, key.encode()) + ld(2, value))

    ex = ld(1, feature("img", ld(1, ld(1, b"jpeg"))) + feature("y", ld(3, ld(1, bytes([7])))))
    (d / "in").mkdir()
    record = struct.pack("<Q", len(ex)) + b"\0" * 4 + ex + b"\0" * 4
    (d / "in" / "0.tfrecord").write_bytes(record * 2)


def _datasets(d: Path) -> None:
    _files(d)
    for c in "ab":
        index.files(d / f"d{c}", str(d / "in" / c / "*.jpg"))


def _latents(d: Path) -> None:
    (d / "in").mkdir()
    head = json.dumps({"z": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
    for i in range(3):
        (d / "in" / f"{i}.safetensors").write_bytes(
            struct.pack("<Q", len(head)) + head + bytes([i] * 4)
        )


def _parquet(d: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"image": [b"a", b"bc"], "y": [1, 2]}), d / "t.parquet")


def _lance(d: Path) -> None:
    lance = pytest.importorskip("lance")
    import pyarrow as pa

    table = pa.table({"image": pa.array([b"a", b"bc"], pa.large_binary()), "y": [1, 2]})
    lance.write_dataset(table, str(d / "in"), data_storage_version="legacy")


def _audio(d: Path) -> None:
    import wave

    (d / "in" / "c").mkdir(parents=True)
    for i in range(2):
        with wave.open(str(d / "in" / "c" / f"{i}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(np.full(800, i, np.int16).tobytes())


def _task(d: Path) -> None:
    nib = pytest.importorskip("nibabel")
    (d / "in").mkdir()
    cases = []
    for i in range(2):
        for part, dtype in (("image", np.int16), ("label", np.uint8)):
            a = (np.arange(512) % (i + 2)).reshape(8, 8, 8).astype(dtype)
            nib.save(nib.Nifti1Image(a, np.eye(4)), d / "in" / f"{part}{i}.nii.gz")
        cases.append({"image": f"image{i}.nii.gz", "label": f"label{i}.nii.gz"})
    (d / "in" / "dataset.json").write_text(json.dumps({"training": cases}))


def _text(d: Path) -> None:
    tk = pytest.importorskip("tokenizers")
    words = {w: i for i, w in enumerate(("<unk>", "a", "b"))}
    t = tk.Tokenizer(tk.models.WordLevel(words, unk_token="<unk>"))
    t.pre_tokenizer = tk.pre_tokenizers.Whitespace()
    t.save(str(d / "tok.json"))
    (d / "t.jsonl").write_text('{"body": "a b"}\n{"body": "b"}\n')


T = index.Template
CASES: dict[str, tuple[Callable[[Path], None], str, Callable[[Path, Path], index.Indexed]]] = {
    "index files": (
        _files,
        "{out} {d}/in/**/*.jpg --column img --fields-from-path {{k}}/{{n:d}}.jpg --label k "
        "--classes z a b",
        lambda o, d: index.files(
            o,
            f"{d}/in/**/*.jpg",
            column="img",
            fields_from_path=T("{k}/{n:d}.jpg", label="k", classes=["z", "a", "b"]),
        ),
    ),
    "index table": (
        _table_file,
        "{out} {d}/t.jsonl --file-columns image --scalars y --root-dir {d}",
        lambda o, d: index.table(
            o,
            rows_path=d / "t.jsonl",
            file_columns={"image": index.File()},
            scalars=["y"],
            root_dir=d,
        ),
    ),
    "index shards": (
        _shard,
        "{out} {d}/in --image-ext jpg --text-ext cls txt --key {{id}}",
        lambda o, d: index.shards(
            o, d / "in", image_ext=["jpg"], text_ext=["cls", "txt"], key=T("{id}")
        ),
    ),
    "index tokens": (
        _tokens,
        "{out} {d}/in/*.npy --format numpy --fields-from-path {{name}}.npy",
        lambda o, d: index.tokens(
            o,
            f"{d}/in/*.npy",
            format=index.TokenFormat.NUMPY,
            fields_from_path=T("{name}.npy"),
        ),
    ),
    "index lines": (
        _lines,
        "{out} {d}/in/0.jsonl --fields a --skip-header",
        lambda o, d: index.lines(o, [d / "in" / "0.jsonl"], fields=["a"], skip_header=True),
    ),
    "index tfrecord": (
        _record,
        "{out} {d}/in/*.tfrecord --features img=bytes:image y=int",
        lambda o, d: index.tfrecord(
            o, f"{d}/in/*.tfrecord", features={"img": index.Bytes("image"), "y": index.Int("y")}
        ),
    ),
    "index lance": (
        _lance,
        "{out} {d}/in --blobs image --columns y",
        lambda o, d: index.lance(o, d / "in", blobs=["image"], columns=["y"]),
    ),
    "index union": (
        _datasets,
        "{out} {d}/da {d}/db --names x y",
        lambda o, d: index.union(
            o, [forebay.Dataset(d / "da"), forebay.Dataset(d / "db")], names=["x", "y"]
        ),
    ),
    "ingest images": (
        _files,
        "{out} {d}/in --seed none --classes b a",
        lambda o, d: ingest.images(o, d / "in", seed=None, classes=["b", "a"]),
    ),
    "ingest tensors": (
        _latents,
        "{out} {d}/in --keys z --seed 3",
        lambda o, d: ingest.tensors(o, d / "in", keys=["z"], seed=3),
    ),
    "ingest parquet": (
        _parquet,
        "{out} {d}/t.parquet --blobs image --key y",
        lambda o, d: ingest.parquet(o, d / "t.parquet", ["image"], key="y"),
    ),
    "ingest video": (
        _audio,
        "{out} {d}/in/c/0.wav {d}/in/c/1.wav --workers 1 --transcode-audio flac",
        lambda o, d: ingest.video(
            o,
            [d / "in" / "c" / f"{i}.wav" for i in range(2)],
            workers=1,
            transcode_audio=forebay.Codec.FLAC,
        ),
    ),
    "ingest volumes": (
        _task,
        "{out} {d}/in --limit 1 --chunk 4",
        lambda o, d: ingest.volumes(o, list(ingest.msd_cases(d / "in"))[:1], chunk=4),
    ),
    "ingest tokenize": (
        _text,
        "{out} {d}/t.jsonl {d}/tok.json --column body --eos 0",
        lambda o, d: ingest.tokenize(o, d / "t.jsonl", str(d / "tok.json"), column="body", eos=0),
    ),
}


def test_every_dataset_command_is_compared_with_python() -> None:
    assert set(CASES) == {" ".join(c) for c in LEAVES if c[0] in ("index", "ingest")}


def _needs(command: str) -> None:
    if command == "ingest video" and shutil.which("ffmpeg") is None:
        pytest.skip("--transcode-audio needs ffmpeg")


@pytest.mark.parametrize("command", CASES)
def test_the_command_does_what_the_function_does(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make, argv, python = CASES[command]
    _needs(command)
    make(tmp_path)
    args = argv.format(out=tmp_path / "cli", d=tmp_path).split()
    assert _exit([*command.split(), *args]) == 0, capsys.readouterr().err
    made = python(tmp_path / "py", tmp_path)
    out = capsys.readouterr().out
    assert f"dataset:  {tmp_path / 'cli'}\nrows:     {made.rows}\n" in out
    _same(tmp_path / "cli", made)


def test_paths_given_one_by_one_are_files(tmp_path: Path) -> None:
    from forebay._cli._parser import paths

    (tmp_path / "a[1].txt").write_text("")
    (tmp_path / "list.txt").write_text("")
    one, listing = str(tmp_path / "a[1].txt"), str(tmp_path / "list.txt")
    assert paths(["x/*.jpg"]) == "x/*.jpg" and paths(["a", "b"]) == ["a", "b"]
    assert paths([one]) == [one] and paths(["no.jpg"]) == ["no.jpg"]
    assert paths([listing]) == [listing] and paths([listing], listing=(".txt",)) == listing


def test_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _files(tmp_path)
    ingest.images(tmp_path / "ds", tmp_path / "in")
    argv = ["report", str(tmp_path / "ds"), "--global-batch-size", "2", "--epochs", "1"]
    argv += ["--html-path", str(tmp_path / "r.html")]
    assert _exit(argv) == 0
    assert "global shuffle" in capsys.readouterr().out
    assert (tmp_path / "r.html").read_text().lstrip().startswith("<")
    assert _exit([*argv, "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["html_path"] == str(tmp_path / "r.html") and "global shuffle" in got["strategies"]


@pytest.mark.parametrize("command", CASES)
def test_json_is_all_of_the_output(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    make, argv, _ = CASES[command]
    _needs(command)
    make(tmp_path)
    monkeypatch.chdir(tmp_path)
    # Relative paths in, absolute ones out.
    assert _exit([*command.split(), *argv.format(out="cli", d=".").split(), "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert set(got) == {"dataset_dir", "rows", "columns", "manifest_path", "replaced"}
    assert got["replaced"] is None
    assert got["rows"] == _manifest.read_manifest(str(tmp_path / "cli"))[0].num_rows
    manifest = Path(got["manifest_path"])
    assert manifest.is_absolute() and manifest.is_file()
    assert manifest.parent == tmp_path / "cli" / "_forebay"


def test_every_command_that_prints_a_result_has_json(capsys: pytest.CaptureFixture[str]) -> None:
    for command in LEAVES:
        assert _exit([*command, "--help"]) == 0
        assert "--json" in capsys.readouterr().out, command
    assert _exit(["info", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["version"] == forebay.__version__ and "cores" in got


def test_messages_have_the_commands_spelling() -> None:
    from forebay._cli._spelling import spelled

    options, places = (
        ["dtype", "format", "root_dir", "image_ext", "overwrite", "keys"],
        ["shards_dir"],
    )
    for python, command in (
        (
            "pass format=forebay.index.TokenFormat.RAW and its dtype=",
            "pass --format raw and its --dtype",
        ),
        ("pass root_dir='a b'", "pass --root-dir 'a b'"),
        ("Pass image_ext=('png',) (the image)", "Pass --image-ext png (the image)"),
        ("a dataset (overwrite=True replaces it)", "a dataset (--overwrite replaces it)"),
        ("forebay.ingest.tensors(keys=): no 'q'", "forebay ingest tensors: --keys: no 'q'"),
        ("forebay.ingest.images('in', 'a b')", "forebay ingest images in 'a b'"),
        ("an http(s) shards_dir= is", "an http(s) SHARDS_DIR is"),
        ("/data/keys=1/x and 'keys=2/y'", "/data/keys=1/x and 'keys=2/y'"),
        ("forebay.index.File(offset=)", "forebay.index.File(offset=)"),
        ("Read it as forebay.index.Int('y')", "Read it as int:y"),
    ):
        assert spelled(python, options, places) == command


def test_warnings_are_one_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _files(tmp_path)
    (tmp_path / "in" / "a" / "notes.txt").write_text("x")
    code = "import sys; from forebay._cli import main; sys.exit(main())"
    argv = ["ingest", "images", str(tmp_path / "o"), str(tmp_path / "in")]
    done = subprocess.run([sys.executable, "-c", code, *argv], capture_output=True, text=True)
    lines = [x for x in done.stderr.splitlines() if "left out" in x]
    assert done.returncode == 0 and len(lines) == 1
    assert lines[0].startswith("forebay: warning: forebay ingest images: left out 1 of 4 files")
    assert "UserWarning" not in done.stderr


def test_a_tokenizer_path_that_does_not_exist_is_not_a_hub_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from forebay.text import local_path

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    (tmp_path / "t.txt").write_text("a")
    (tmp_path / "empty").mkdir()
    monkeypatch.chdir(tmp_path)
    for given in ("no/tok.json", "./tok", "/no/tok", "a/b/c", "empty"):
        assert _exit(["ingest", "tokenize", "o", "t.txt", given]) == 1
        assert "no " in (err := capsys.readouterr().err) and given.removeprefix("./") in err
    with pytest.raises(FileNotFoundError):
        local_path("f", Path("gpt2"))
    assert [local_path("f", x) for x in ("gpt2", "openai-community/gpt2")]


def test_a_missing_package_is_named_with_its_install_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from forebay import _calibrate

    def missing(_: object) -> None:
        raise ModuleNotFoundError("No module named 'lance.file'", name="lance.file")

    monkeypatch.setattr(_calibrate, "calibrate", missing)
    assert _exit(["calibrate"]) == 1
    assert "pip install pylance" in capsys.readouterr().err


def test_calibrate_writes_what_was_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from forebay import _calibrate

    given: list[list[str]] = []
    measured: dict[str, Any] = {
        "machine": {"gpu": "g", "cpu": "c", "cores": 4}, "picture_px": None, "nvdec_files": None,
        "nvdec_fps_360p": 1.0, "nvdec_fps_720p": 1.0, "cpu_decode_ns_per_px": 2.0,
        "cpu_decode_source": "s", "nvcomp_zstd_gbps": None, "h2d_gbps": 3.0,
    }  # fmt: skip
    monkeypatch.setattr(_calibrate, "calibrate", lambda v: given.append(list(v)) or measured)
    path = tmp_path / "new" / "c.json"
    assert _exit(["calibrate", "--videos", "a.mp4", "b.mp4", "--json-path", str(path)]) == 0
    assert given == [["a.mp4", "b.mp4"]] and json.loads(path.read_text()) == measured
    assert "pinned H2D 3.0 GB/s" in capsys.readouterr().out


def test_calibrate_says_that_it_has_no_kernels(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from forebay import _forebay, kernels

    def missing(name: str) -> str:
        raise RuntimeError("CUDA_ERROR_NOT_FOUND")

    done: list[int] = []
    monkeypatch.setattr("shutil.which", lambda name: name)
    monkeypatch.setattr(_forebay, "HAS_CUDA", True, raising=False)
    monkeypatch.setattr(_forebay, "cuda_compute_capability", lambda d: (7, 5), raising=False)
    monkeypatch.setattr(_forebay, "triton_kernel_source", missing, raising=False)
    monkeypatch.setattr(kernels, "ensure_compiled", lambda: done.append(1) or {})
    assert _exit(["calibrate"]) == 1
    assert done == [1] and "Install Triton, or a release wheel" in capsys.readouterr().err


def test_calibrate_measures_the_gpu(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or shutil.which("ffmpeg") is None:
        pytest.skip("needs a GPU and ffmpeg")
    path = tmp_path / "c.json"
    code = "import sys; from forebay._cli import main; sys.exit(main())"
    done = subprocess.run(
        [sys.executable, "-c", code, "calibrate", "--json-path", str(path)],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(path.read_text())["nvdec_fps_360p"] > 0


def test_video_savings_needs_a_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("shutil.which", lambda name: name)
    assert _exit(["video-savings", str(tmp_path)]) == 1
    got = capsys.readouterr()
    assert "has 0 images" in got.err and repr(str(tmp_path)) in got.err and not got.out


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_video_savings_takes_relative_paths_with_quotes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    Image = pytest.importorskip("PIL.Image")
    frames = tmp_path / "it's a sequence"
    frames.mkdir()
    for i in range(3):
        a = np.random.default_rng(i).integers(0, 255, (64, 64, 3), np.uint8)
        Image.fromarray(a).save(frames / f"it's {i}.png")
    monkeypatch.chdir(tmp_path)
    assert _exit(["video-savings", frames.name, "--frames", "3"]) == 0
    assert "| it's a sequence | 3 | hevc444-crf10 |" in capsys.readouterr().out


def test_kernels_bundle_takes_kernels_of_a_module_in_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from forebay import kernels

    (tmp_path / "cli_test_kernels.py").write_text("ONE = 'one'\nMORE = ['two', 'three']\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    calls: list[Any] = []
    monkeypatch.setattr(kernels, "bundle", lambda *a, **k: calls.append((a, k)) or [("k", 80)])
    refs = ["cli_test_kernels:ONE", "cli_test_kernels:MORE"]
    argv = ["kernels", "bundle", "out", "--kernels", *refs, "--archs", "80", "90", "--ptx"]
    assert _exit(argv) == 0
    want = (("out", ["one", "two", "three"], [80, 90]), {"builtins": False, "ptx": True})
    assert calls == [want] and "1 kernels written to out" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "code", "match"),
    [
        (["no-such"], 2, "invalid choice: 'no-such'"),
        (["index", "files", "o"], 2, "the following arguments are required: FILE_PATHS"),
        (["index", "files", "o", "x", "--colum", "a"], 2, "(did you mean --column?)"),
        (["index", "files", "o", "x", "--root_dir=a"], 2, "(did you mean --root-dir?)"),
        (["index", "files", "o", "x", "--rootdir", "a"], 2, "usage: forebay index files"),
        (["index", "files", "o", "x", "--relative-to-dir", "a"], 2, "--fields-from-path"),
        (
            ["index", "files", "o", "x", "--fields-from-path", "imagefolder"],
            2,
            "(did you mean image-folder?)",
        ),
        (["index", "images", "o", "x"], 2, "'forebay ingest images' copies them"),
        (["ingest", "files", "o", "x"], 2, "'forebay index files' takes files where they are"),
        (["ingest", "lance", "o", "x"], 2, "Did you mean 'forebay index lance'?"),
        (["tokenize", "o", "x"], 2, "Did you mean 'forebay ingest tokenize'?"),
        (["calibrat"], 2, "Did you mean 'forebay calibrate'?"),
        (["index", "files", "o", "x", "--label", "a"], 2, "--label names a field"),
        (["index", "tfrecord", "o", "x", "--features", "a=blob"], 2, "FEATURE=TYPE"),
        (["index", "tokens", "o", "x", "--format", "zip"], 2, "'zip' is not one of megatron"),
        (["ingest", "images", "o", "x", "--seed", "x"], 2, "--seed"),
        (["ingest", "parquet", "o", "x"], 2, "--blobs"),
        (["kernels", "bundle", "o"], 2, "nothing to compile"),
        (["index", "files", "o", "no/*.jpg"], 1, "no/*.jpg"),
        (["ingest", "tensors", "o", "no.safetensors"], 1, "no.safetensors"),
        (["report", "no-such-dataset"], 1, "no-such-dataset"),
    ],
)
def test_errors(
    argv: list[str], code: int, match: str, tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    assert _exit(argv) == code
    out, err = capsys.readouterr()
    assert match in err and "Traceback" not in err and not out
    if code == 1:
        assert err.startswith("forebay: error: ") and err.count("\n") == 1


@pytest.mark.parametrize("before", [True, False])
def test_traceback(before: bool, tmp_path: Path) -> None:
    argv = ["index", "files", str(tmp_path / "o"), str(tmp_path / "no" / "*.jpg")]
    argv = ["--traceback", *argv] if before else [*argv, "--traceback"]
    with pytest.raises((ValueError, OSError)):
        _cli.main(argv)


def test_the_module_runs_the_command(tmp_path: Path) -> None:
    def run(*argv: str) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "-m", "forebay", *argv]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=tmp_path)

    assert run().stdout.startswith("usage: forebay ")
    assert run("--version").stdout == f"forebay {forebay.__version__}\n"
    r = run("index", "files", "o", "no/*.jpg")
    assert r.returncode == 1 and r.stderr.count("\n") == 1 and "Traceback" not in r.stderr


@pytest.mark.skipif(not PAGE.is_file(), reason="needs the repository's docs")
def test_the_reference_page_names_every_command_and_option() -> None:
    text = PAGE.read_text()
    for command in LEAVES:
        assert f"`forebay {' '.join(command)}" in text, command
    known: set[str] = set()

    def walk(p: argparse.ArgumentParser) -> None:
        for a in p._actions:
            known.update(a.option_strings)
            if isinstance(a, argparse._SubParsersAction):
                for q in a.choices.values():
                    walk(q)

    walk(_cli.parser())
    assert set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", text)) <= known


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a process without a signal")
def test_a_terminated_ingest_deletes_what_it_wrote(tmp_path: Path) -> None:
    (tmp_path / "in" / "a").mkdir(parents=True)
    (tmp_path / "in" / "a" / "0.jpg").write_bytes(
        b"\xff\xd8\xff\xc0\x00\x11\x08\x00\x08\x00\x08\x03" + bytes(20)
    )
    code = (
        "import sys, time\n"
        "from forebay import _cli\n"
        "from forebay.ingest import _images\n"
        "real = _images.batches\n"
        "def slow(items):\n"
        "    yield from real(items)\n"
        "    print('written', flush=True)\n"
        "    time.sleep(60)\n"
        "_images.batches = slow\n"
        "sys.exit(_cli.main(sys.argv[1:]))\n"
    )
    argv = ["ingest", "images", str(tmp_path / "out"), str(tmp_path / "in")]
    p = subprocess.Popen([sys.executable, "-c", code, *argv], stdout=subprocess.PIPE, text=True)
    assert p.stdout is not None and p.stdout.readline() == "written\n"
    p.terminate()
    assert p.wait(30) == 143 and not (tmp_path / "out").exists()
    p.stdout.close()
