"""`forebay.ingest`: each function writes a dataset, takes a `Path`, returns its `Indexed`."""

import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import warnings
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
    _, b = next(pipe.to_numpy().steps())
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
        _, b = next(pipe.to_numpy().steps())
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
    Image.new("RGB", (7, 5)).save(images_dir / "b" / "old.bmp")
    with pytest.warns(UserWarning) as w:
        ix = ingest.images(tmp_path / "ds", images_dir, seed=None)
    said = [str(x.message) for x in w]
    assert len(said) == 2 and w[0].filename == __file__ == w[1].filename
    assert (
        "left out 4 of 8 files: not images: 1 without an extension; images of a format" in said[0]
    )
    assert "does not read: 1 BMP; damaged images: 2 .jpg" in said[0]
    # A class all of whose files were left out keeps its number, as in the images read in place.
    assert re.search("no samples in 1 class folders \\(aa\\)", said[1])
    assert _column(ix, "label") == [0, 0, 2, 2]
    assert ix.dataset.classes == ["a", "aa", "b"]
    assert list(forebay.attributes(ix.dataset).names["class"]) == ["a", "aa", "b"]
    with pytest.warns(UserWarning, match=r"no samples in 1 class folders \(aa\)"):
        there = forebay.index.files(
            tmp_path / "m",
            images_dir / "**" / "*.jpg",
            fields_from_path=forebay.index.IMAGE_FOLDER,
        )
    assert there.dataset.classes == ["a", "aa", "b"]


def test_class_folders_and_given_classes(tmp_path: Path, images_dir: Path) -> None:
    train = ["b", "a", "z"]
    ix = ingest.images(tmp_path / "ds", images_dir, seed=None, classes=train)
    assert ix.dataset.classes == train and _column(ix, "label") == [1, 0, 0]
    with pytest.raises(ValueError, match=r"classes \['b'\] are not in classes= \(1 names\)"):
        ingest.images(tmp_path / "no", images_dir, classes=["a"])
    with pytest.raises(ValueError, match="'a' listed twice"):
        ingest.images(tmp_path / "no", images_dir, classes=["a", "b", "a"])
    template = forebay.index.Template("{class}/**", label="class", classes=train)
    # An empty folder outside the list is a mistake too.
    (images_dir / "new").mkdir()
    with pytest.raises(ValueError, match="'new'"):
        forebay.index.files(tmp_path / "m", images_dir / "*" / "*.jpg", fields_from_path=template)
    # A folder that the pattern does not cover is no class of it.
    folder = forebay.index.IMAGE_FOLDER
    ix = forebay.index.files(tmp_path / "m", images_dir / "[ab]" / "*.jpg", fields_from_path=folder)
    assert ix.dataset.classes == ["a", "b"]


def test_images_directly_in_the_root_are_named(tmp_path: Path, images_dir: Path) -> None:
    (images_dir / "loose.jpg").write_bytes(_jpeg(8, 8))
    (images_dir / "notes.txt").write_text("x")
    with pytest.warns(UserWarning, match=r"left out 1 images that are directly in .*loose\.jpg"):
        ingest.images(tmp_path / "ds", images_dir)


def test_images_that_cannot_be_read_raise(tmp_path: Path, images_dir: Path) -> None:
    try:
        (images_dir / "a" / "gone.jpg").symlink_to(tmp_path / "nowhere.jpg")
    except OSError:
        pytest.skip("symlinks need a right here")
    with pytest.raises(FileNotFoundError, match=r"gone\.jpg"):
        ingest.images(tmp_path / "ds", images_dir)
    assert not (tmp_path / "ds").exists()


def test_images_without_any_image_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "i" / "c").mkdir(parents=True)
    (tmp_path / "i" / "c" / "0.jpg").write_text("x")
    with pytest.raises(ValueError, match=r"none of the 1 files .* is an image .*c.0\.jpg"):
        ingest.images(tmp_path / "o", tmp_path / "i")
    assert not (tmp_path / "o").exists()


def _wav(path: Path, seconds: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 8000, 0, "NONE", ""))
        f.writeframes(bytes(int(16000 * seconds)))


def test_video_takes_a_directory_of_audio(tmp_path: Path) -> None:
    for name in ("dog/0.wav", "dog/._0.wav", ".cache/1.wav"):
        _wav(tmp_path / "a" / name)
    (tmp_path / "a" / "notes.txt").write_text("x")
    ix = ingest.video(tmp_path / "o", tmp_path / "a")
    assert ix.rows == 1 and _column(ix, "duration_s") == [1.0]
    assert list(forebay.attributes(ix.dataset).names["class"]) == ["dog"]


def test_video_classes_are_the_folders(tmp_path: Path) -> None:
    for name in ("cat/0.wav", "dog/deep/1.wav"):
        _wav(tmp_path / "a" / name)
    (tmp_path / "a" / "cow").mkdir()
    with pytest.warns(UserWarning, match=r"no samples in 1 class folders \(cow\)"):
        ix = ingest.video(tmp_path / "o", tmp_path / "a", seed=None)
    assert ix.dataset.classes == ["cat", "cow", "dog"] and _column(ix, "label") == [0, 2]
    order = ["dog", "cow", "cat"]
    ix = ingest.video(tmp_path / "p", tmp_path / "a", seed=None, classes=order)
    assert ix.dataset.classes == order and _column(ix, "label") == [2, 0]
    with pytest.raises(ValueError, match="'cow'"):
        ingest.video(tmp_path / "q", tmp_path / "a", classes=["dog", "cat"])
    _wav(tmp_path / "a" / "loose.wav")
    with pytest.warns(UserWarning, match=r"1 of 3 files are in no class folder .*loose\.wav"):
        ingest.video(tmp_path / "q", tmp_path / "a", classes=order)


def test_video_warns_when_the_folders_give_no_class(tmp_path: Path) -> None:
    for name in ("cat/0.wav", "dog/1.wav"):
        _wav(tmp_path / "a" / name)
    for k, given in enumerate(
        (str(tmp_path / "a" / "*"), [tmp_path / "a" / "cat", tmp_path / "a" / "dog"],
         str(tmp_path / "a" / "*" / "*.wav"))
    ):  # fmt: skip
        with pytest.warns(UserWarning, match="pass the parent directory"):
            ix = ingest.video(tmp_path / f"o{k}", given)
        assert _column(ix, "label") == [-1, -1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ingest.video(tmp_path / "one", tmp_path / "a" / "cat")


def test_video_leaves_out_damaged_files_and_other_formats(tmp_path: Path) -> None:
    for name in ("cat/0.wav", "cat/2.wav"):
        _wav(tmp_path / "a" / name)
    (tmp_path / "a" / "cat" / "1.mp4").write_bytes(b"junk")
    for name in ("0.flv", "1.FLV", "2.mpg"):
        (tmp_path / "a" / "cat" / name).write_bytes(b"x")
    with pytest.warns(UserWarning) as w:
        ix = ingest.video(tmp_path / "o", tmp_path / "a", seed=None)
    said = [str(x.message) for x in w]
    assert len(said) == 2 and w[0].filename == __file__ == w[1].filename
    assert "left out 3 media files" in said[0] and "2 .flv, 1 .mpg" in said[0]
    assert "left out 1 of 3 files" in said[1] and "1.mp4" in said[1]
    assert [ix.dataset[i]["id"] for i in range(ix.rows)] == [0, 1]
    with pytest.raises(ValueError, match=r"none of the 1 files can be ingested: .*1\.mp4"):
        ingest.video(tmp_path / "p", tmp_path / "a" / "cat" / "1.mp4")
    assert not (tmp_path / "p").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg program")
def test_video_containers_and_conversions(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "in"
    src.mkdir()
    picture = ["-f", "lavfi", "-i", "testsrc=d=1:s=176x144:r=10"]
    tone = ["-f", "lavfi", "-i", "sine=d=1:sample_rate=8000"]

    def make(name: str, *args: str) -> None:
        run = ["ffmpeg", "-loglevel", "error", "-y", *args, str(src / name)]
        subprocess.run(run, check=True)

    for ext in ("avi", "3gp", "3g2", "f4v", "m4v"):
        make(f"v.{ext}", *picture, "-c:v", "libx264", "-bf", "0", "-an")
    # AC-3, which forebay does not decode, in a QuickTime file, which cannot hold FLAC.
    make("both.mov", *picture, *tone, "-c:v", "libx264", "-c:a", "ac3")
    make("tone.mka", *tone, "-c:a", "ac3")
    make("tone.wav", *tone)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    flac = forebay.Codec.FLAC
    ix = ingest.video(tmp_path / "o", src, seed=None, gop=0.5, transcode_audio=flac)
    names = [Path(str(ix.dataset[i]["source"])).name for i in range(ix.rows)]
    at = {n: ix.dataset[i] for i, n in enumerate(names)}
    assert len(at) == 8 and not list((tmp_path / "tmp").iterdir())
    assert at["both.mov"]["audio_codec"] == at["tone.mka"]["audio_codec"] == "flac"
    assert at["tone.wav"]["audio_codec"] == "pcm_s16le"
    videos = [n for n in names if not n.startswith("tone")]
    assert {at[n]["video_codec"] for n in videos} == {"h264"}
    # As they are, and encoded again.
    kept = ingest.video(tmp_path / "p", [src / n for n in videos if n != "both.mov"])
    for ds in (kept.dataset, ix.dataset):
        plan = forebay.Plan(
            ds,
            global_batch_size=5,
            where="frames > 0",
            units=forebay.Clips(frames=4),
        )
        _, b = next(forebay.Pipeline(plan, forebay.Video("media")).to_numpy().steps())
        assert b["failures"] == 0 and b["video"].std() > 0


def test_tensors_searches_subfolders(tmp_path: Path) -> None:
    for i, d in enumerate(("t", "t/deep/er", "t/.hidden")):
        (tmp_path / d).mkdir(parents=True)
        _tensor_file(tmp_path / d / f"{i}.safetensors", i)
    assert ingest.tensors(tmp_path / "ds", tmp_path / "t").rows == 2


def test_index_files_of_a_directory_says_which_pattern(tmp_path: Path, images_dir: Path) -> None:
    (images_dir / "a" / "notes.txt").write_text("x")
    for given in (images_dir, [images_dir], str(images_dir)):
        with pytest.raises(IsADirectoryError, match=r"images.+\*\*.+\*\.jpg"):
            forebay.index.files(tmp_path / "m", given)


def test_parquet_says_that_it_needs_pyarrow(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(ImportError, match="pip install pyarrow"):
        ingest.parquet(tmp_path / "o", "x.parquet", ["image"])
