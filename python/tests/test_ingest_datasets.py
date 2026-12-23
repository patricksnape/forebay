"""`forebay.ingest`: each function writes a dataset, takes a `Path`, returns its `Indexed`."""

import json
import struct
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import ingest


def _jpeg(width: int, height: int) -> bytes:
    """A JPEG's header: enough for the sizes, which is all that ingest reads."""
    return b"\xff\xd8\xff\xc0\x00\x11\x08" + struct.pack(">HH", height, width) + b"\x03" + b"." * 20


@pytest.fixture
def images_dir(tmp_path: Path) -> Path:
    for i, c in enumerate("bba"):
        (tmp_path / "images" / c).mkdir(parents=True, exist_ok=True)
        (tmp_path / "images" / c / f"{i}.jpg").write_bytes(_jpeg(30 + i, 20))
    return tmp_path / "images"


def _tensor_file(path: Path, value: int, shape: tuple[int, ...] = (2, 3)) -> None:
    a = np.full(shape, value, np.float32).tobytes()
    head = {"z": {"dtype": "F32", "shape": list(shape), "data_offsets": [0, len(a)]}}
    text = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + a)


def _column(ix: forebay.index.Indexed, name: str) -> list[object]:
    pipe = forebay.Pipeline(
        forebay.Plan(ix.dataset, global_batch_size=ix.rows, seed=0, shuffle=forebay.Shuffle.NONE),
        forebay.Fields(name),
    )
    _, b = next(iter(pipe.to_numpy()))
    return list(b[name].tolist())


def test_images(tmp_path: Path, images_dir: Path, capfd: pytest.CaptureFixture[str]) -> None:
    ix = ingest.images(tmp_path / "ds", images_dir, seed=None)
    assert isinstance(ix, forebay.index.Indexed) and ix.rows == 3
    assert ix.dataset.dataset_dir == str(tmp_path / "ds") and Path(ix.manifest_path).is_file()
    assert _column(ix, "label") == [0, 1, 1] and _column(ix, "width") == [32, 30, 31]
    # The seed orders the rows, and a dataset already there is replaced.
    orders = set()
    for s in range(8):
        ix = ingest.images(tmp_path / "ds", images_dir, seed=s, overwrite=True)
        orders.add(tuple(_column(ix, "width")))
    assert len(orders) > 1
    # What was done goes to the log, not to standard output.
    forebay.log.flush()
    out, err = capfd.readouterr()
    assert out == "" and "3 images written to" in err


def test_tensors(tmp_path: Path) -> None:
    (tmp_path / "t").mkdir()
    for i in range(3):
        _tensor_file(tmp_path / "t" / f"{i}.safetensors", i)
    given = (tmp_path / "t", str(tmp_path / "t" / "*.safetensors"),
             sorted((tmp_path / "t").iterdir()))  # fmt: skip
    for k, paths in enumerate(given):
        ix = ingest.tensors(tmp_path / f"ds{k}", paths, seed=None)
        pipe = forebay.Pipeline(
            forebay.Plan(ix.dataset, global_batch_size=3, seed=0, shuffle=forebay.Shuffle.NONE),
            forebay.Tensor("z"),
        )
        _, b = next(iter(pipe.to_numpy()))
        assert b["z"].dtype == np.float32 and b["z"][:, 0, 0].tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match=r"keys=\): no 'y' in .*have 'z'"):
        ingest.tensors(tmp_path / "e", tmp_path / "t", keys=["y"])
    _tensor_file(tmp_path / "t" / "9.safetensors", 1, (3, 3))
    with pytest.raises(ValueError, match="z is float32"):
        ingest.tensors(tmp_path / "e", tmp_path / "t", seed=None)


def test_volumes(tmp_path: Path) -> None:
    lab = (np.arange(512) % 2).reshape(8, 8, 8).astype(np.uint8)
    ix = ingest.volumes(tmp_path / "ds", [(np.full((8, 8, 8), 7, np.int16), lab)], chunk=4)
    assert ix.rows == 1 and {"image", "label", "patch_index"} <= set(ix.columns)
    # The version returned has how the chunks were encoded.
    from forebay import _manifest

    assert ix.manifest_path == _manifest.current(str(tmp_path / "ds" / "_forebay"))
    (tmp_path / "task").mkdir()
    cases = [{"image": "./i/a.nii.gz", "label": "./l/a.nii.gz"}]
    (tmp_path / "task" / "dataset.json").write_text(json.dumps({"training": cases}))
    ((image, _, name),) = ingest.msd_cases(tmp_path / "task")
    assert Path(image) == tmp_path / "task" / "i" / "a.nii.gz" and name == "a"


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (lambda d: ingest.images(d.parent / "o", d), ValueError, "no class directory"),
        (lambda d: ingest.images(d / "o", d / "i", seed=-1), ValueError, r"images\(seed=\)"),
        (lambda d: ingest.tensors(d / "o", d / "no"), FileNotFoundError, r"tensors\(tensor_paths="),
        (lambda d: ingest.tensors(d / "o", d), ValueError, "no .safetensors files"),
        (lambda d: ingest.video(d / "o", str(d / "*.mp4")), ValueError, "no files match"),
        (lambda d: ingest.video(d / "o", []), ValueError, "the list is empty"),
        (lambda d: ingest.video(d / "o", d / "i"), ValueError, "no media files"),
        (lambda d: ingest.video(d / "o", d, gop=0), ValueError, r"video\(gop=\)"),
        (lambda d: ingest.video(d / "o", d, encoder="x264"), TypeError, "Encoder"),
        (
            lambda d: ingest.video(d / "o", d, gop=1, ffmpeg="no-such-ffmpeg"),
            FileNotFoundError,
            "no program 'no-such-ffmpeg'",
        ),
    ],
)
def test_errors_say_what_to_change(call, error, match, tmp_path: Path) -> None:
    (tmp_path / "i" / "c").mkdir(parents=True)
    (tmp_path / "i" / "c" / "0.jpg").write_bytes(_jpeg(8, 8))
    if "class directory" in match:
        tmp_path = tmp_path / "i" / "c"
    with pytest.raises(error, match=match):
        call(tmp_path)
    assert not (tmp_path / "o").exists()


def test_images_leaves_out_what_is_not_an_image(tmp_path: Path, images_dir: Path) -> None:
    pytest.importorskip("PIL")
    from PIL import Image

    (images_dir / "a" / "deep").mkdir()
    # An image by its content, whatever its name.
    Image.new("RGB", (7, 5)).save(images_dir / "a" / "deep" / "pixels.bin", "PNG")
    (images_dir / "b" / ".DS_Store").write_bytes(b"x")
    (images_dir / ".ipynb_checkpoints").mkdir()
    (images_dir / ".ipynb_checkpoints" / "0.jpg").write_bytes(_jpeg(8, 8))
    ix = ingest.images(tmp_path / "ok", images_dir, seed=None)
    assert _column(ix, "width") == [32, 7, 30, 31] and _column(ix, "height")[1] == 5
    (images_dir / "aa").mkdir()
    (images_dir / "aa" / "README").write_text("not an image")
    (images_dir / "b" / "empty.jpg").write_bytes(b"")
    (images_dir / "b" / "junk.jpg").write_bytes(b"junk" * 100)
    with pytest.warns(UserWarning, match=r"left out 3 of 7 files.*README.*No class .* aa") as w:
        ix = ingest.images(tmp_path / "ds", images_dir, seed=None)
    assert w[0].filename == __file__
    # The labels and class names are those of the images indexed in place.
    assert _column(ix, "label") == [0, 0, 1, 1]
    names = forebay.attributes(ix.dataset).names["class"]
    (images_dir / "aa").rename(tmp_path / "gone")
    there = forebay.index.files(
        tmp_path / "m",
        [images_dir / "a" / "2.jpg", images_dir / "b" / "0.jpg"],
        fields_from_path=forebay.index.IMAGE_FOLDER,
    )
    assert list(names) == ["a", "b"] == list(forebay.attributes(there.dataset).names["class"])


def test_images_without_any_image_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "i" / "c").mkdir(parents=True)
    (tmp_path / "i" / "c" / "0.jpg").write_text("x")
    with pytest.raises(ValueError, match=r"none of the 1 files .* is an image .*c/0\.jpg"):
        ingest.images(tmp_path / "o", tmp_path / "i")
    assert not (tmp_path / "o").exists()


def test_video_takes_a_directory_of_audio(tmp_path: Path) -> None:
    (tmp_path / "a" / "dog").mkdir(parents=True)
    for name in ("0.wav", "._0.wav"):
        with wave.open(str(tmp_path / "a" / "dog" / name), "wb") as f:
            f.setparams((1, 2, 8000, 0, "NONE", ""))
            f.writeframes(bytes(16000))
    (tmp_path / "a" / "notes.txt").write_text("x")
    ix = ingest.video(tmp_path / "o", tmp_path / "a")
    assert ix.rows == 1 and _column(ix, "duration_s") == [1.0]
    assert list(forebay.attributes(ix.dataset).names["class"]) == ["dog"]


def test_index_files_of_a_directory_says_which_pattern(tmp_path: Path, images_dir: Path) -> None:
    (images_dir / "a" / "notes.txt").write_text("x")
    for given in (images_dir, [images_dir], str(images_dir)):
        with pytest.raises(IsADirectoryError, match=r"images/\*\*/\*\.jpg"):
            forebay.index.files(tmp_path / "m", given)


def test_parquet_says_that_it_needs_pyarrow(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(ImportError, match="pip install pyarrow"):
        ingest.parquet(tmp_path / "o", "x.parquet", ["image"])
