"""forebay.ingest.from_loader: an existing loader's samples written under a schema, checked for
randomness."""

from __future__ import annotations

import io
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import _forebay, writer


class Scans:
    """A map-style dataset: a ragged float volume, an RGB image, a 16-bit mask, bytes, a label and a
    name."""

    def __len__(self) -> int:
        return 10

    def __getitem__(self, i: int) -> dict:
        # Seeded by the index: deterministic.
        rng = np.random.default_rng(i)
        return {
            "volume": rng.random((1 + i % 3, 4)).astype(np.float32),
            "image": rng.integers(0, 256, (6, 5, 3), dtype=np.uint8),
            "mask": rng.integers(0, 4000, (6, 5), dtype=np.uint16),
            "raw": bytes([i] * (i + 1)),
            "label": i % 4,
            "name": f"scan{i}",
        }


SCHEMA = {
    "volume": writer.Tensor(forebay.DType.FLOAT32, (None, 4)),
    "image": writer.Image(),
    "mask": writer.Image(),
    "raw": writer.Blob(),
    "label": np.int64,
    "name": str,
}


def test_samples_round_trip_through_the_schema(tmp_path: Path) -> None:
    from PIL import Image

    ix = forebay.ingest.from_loader(str(tmp_path / "ds"), Scans(), SCHEMA)
    assert ix.rows == 10
    plan = forebay.Plan(ix.dataset, global_batch_size=10, seed=0, shuffle=forebay.Shuffle.NONE)

    def read(sample: dict) -> dict:
        vol = np.frombuffer(sample["volume"], np.float32).reshape(-1, 4)
        img = np.asarray(Image.open(io.BytesIO(bytes(sample["image"]))))
        mask = np.asarray(Image.open(io.BytesIO(bytes(sample["mask"]))))
        ok = (
            np.array_equal(vol, Scans()[sample["row"]]["volume"])
            and np.array_equal(img, Scans()[sample["row"]]["image"])
            and np.array_equal(mask.astype(np.uint16), Scans()[sample["row"]]["mask"])
            and bytes(sample["raw"]) == Scans()[sample["row"]]["raw"]
        )
        return {"ok": np.bool_(ok)}

    pipe = forebay.Pipeline(
        plan,
        forebay.Python(read, columns=["volume", "image", "mask", "raw"]),
        forebay.Fields("label"),
    ).to_numpy()
    _, b = next(pipe.steps())
    assert np.asarray(b["ok"]).all()
    a = forebay.attributes(ix.dataset)
    assert list(np.asarray(a["label"])) == [i % 4 for i in range(10)]


def test_image_columns_record_their_sizes(tmp_path: Path) -> None:
    ix = forebay.ingest.from_loader(str(tmp_path / "ds"), Scans(), SCHEMA)
    a = forebay.attributes(ix.dataset)
    assert (
        list(np.asarray(a["image_width"])) == [5] * 10
        and list(np.asarray(a["image_height"])) == [6] * 10
    )
    assert (
        list(np.asarray(a["mask_width"])) == [5] * 10
        and list(np.asarray(a["mask_height"])) == [6] * 10
    )

    one = forebay.ingest.from_loader(
        str(tmp_path / "one"),
        [(Scans()[i]["image"], i) for i in range(10)],
        {"image": writer.Image(), "label": np.int64},
        names=["image", "label"],
    )
    plan = forebay.Plan(one.dataset, global_batch_size=10, seed=0, shuffle=forebay.Shuffle.NONE)
    # The stored size: no sizing transform.
    _, b = next(forebay.Pipeline(plan, forebay.Image()).to_numpy().steps())
    assert np.asarray(b["image"]).shape == (10, 3, 6, 5)


def test_tuples_take_names_and_workers_keep_the_order(tmp_path: Path) -> None:
    pytest.importorskip("torch")

    class Pairs:
        def __len__(self) -> int:
            return 40

        def __getitem__(self, i: int) -> tuple:
            return np.full(3, i, np.float32), i

    schema = {"x": writer.Tensor(np.float32, (3,)), "y": np.int64}
    ix = forebay.ingest.from_loader(
        str(tmp_path / "ds"), Pairs(), schema, names=["x", "y"], workers=2
    )
    plan = forebay.Plan(ix.dataset, global_batch_size=40, seed=0, shuffle=forebay.Shuffle.NONE)
    _, b = next(forebay.Pipeline(plan, forebay.Tensor("x"), forebay.Fields("y")).to_numpy().steps())
    np.testing.assert_array_equal(b["x"][:, 0], np.arange(40))
    np.testing.assert_array_equal(b["y"], np.arange(40))


def test_random_samples_are_refused_with_the_generator_that_moved(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    class Jitter(Scans):
        def __getitem__(self, i: int) -> dict:
            s = super().__getitem__(i)
            s["volume"] = s["volume"] + torch.rand(1).item()
            return s

    with pytest.raises(ValueError, match=r"sample 0 gives other values for \['volume'\].*'torch'"):
        forebay.ingest.from_loader(str(tmp_path / "ds"), Jitter(), SCHEMA)


def test_iterables_are_checked_over_two_passes(tmp_path: Path) -> None:
    class Stream:
        def __init__(self, noisy: bool) -> None:
            self.noisy, self.calls = noisy, 0

        def __iter__(self):  # noqa: ANN204
            self.calls += 1
            for i in range(20):
                yield {"x": np.float32(i + (self.calls if self.noisy else 0)), "k": f"s{i}"}

    schema = {"x": np.float32, "k": str}
    ix = forebay.ingest.from_loader(str(tmp_path / "a"), Stream(False), schema, key="k")
    assert ix.rows == 20
    with pytest.raises(ValueError, match="other values for \\['x'\\] on a second pass"):
        forebay.ingest.from_loader(str(tmp_path / "b"), Stream(True), schema, key="k")
    once = iter([{"x": np.float32(1), "k": "a"}])
    with pytest.raises(ValueError, match="deterministic=True"):
        forebay.ingest.from_loader(str(tmp_path / "c"), once, schema, key="k")


def test_values_that_do_not_fit_name_the_sample(tmp_path: Path) -> None:
    class Bad(Scans):
        def __getitem__(self, i: int) -> dict:
            s = super().__getitem__(i)
            if i == 7:
                s["volume"] = np.zeros((2, 5), np.float32)
            return s

    with pytest.raises(ValueError, match=r"shape \(None, 4\).*sample 7"):
        forebay.ingest.from_loader(str(tmp_path / "ds"), Bad(), SCHEMA, check=0)
    with pytest.raises(ValueError, match="unknown"):
        forebay.ingest.from_loader(
            str(tmp_path / "e"), Scans(), {k: v for k, v in SCHEMA.items() if k != "raw"}
        )


class Frames:
    """RGB images of 32 x 48 pixels, recording the size they are stored at (`height`, `width`)."""

    def __init__(self, stored: tuple[int, int] = (32, 48)) -> None:
        self.stored = stored

    def __len__(self) -> int:
        return 6

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng(i)
        return {
            "image": rng.integers(0, 256, (32, 48, 3), dtype=np.uint8),
            "height": self.stored[0],
            "width": self.stored[1],
        }


def _schema(image: writer.Image) -> dict:
    return {"image": image, "height": np.int64, "width": np.int64}


def _pixels(ds: forebay.Dataset, **image: object) -> np.ndarray:
    plan = forebay.Plan(ds, global_batch_size=6, seed=0, shuffle=forebay.Shuffle.NONE)
    _, b = next(forebay.Pipeline(plan, forebay.Image(**image)).to_numpy().steps())
    return np.asarray(b["image"])


def test_fbzc_images_round_trip_exactly(tmp_path: Path) -> None:
    ix = forebay.ingest.from_loader(
        str(tmp_path / "ds"), Frames(), _schema(writer.Image(forebay.Codec.FBZC))
    )
    got = _pixels(ix.dataset, format=forebay.ImageFormat.FBZC)
    # The lane delivers NCHW.
    want = np.stack([Frames()[i]["image"] for i in range(6)]).transpose(0, 3, 1, 2)
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)


def test_fbzc_takes_only_8_bit_rgb(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="8-bit RGB"):
        writer.write(
            str(tmp_path / "ds"),
            {"image": writer.Image(forebay.Codec.FBZC)},
            [{"image": [np.zeros((4, 4), np.uint16)]}],
        )


def test_images_are_resized_while_writing(tmp_path: Path) -> None:
    from PIL import Image

    ix = forebay.ingest.from_loader(
        str(tmp_path / "ds"), Frames(), _schema(writer.Image(short_side=16))
    )
    plan = forebay.Plan(ix.dataset, global_batch_size=6, seed=0, shuffle=forebay.Shuffle.NONE)

    def size(sample: dict) -> dict:
        w, h = Image.open(io.BytesIO(bytes(sample["image"]))).size
        return {"hw": np.asarray([h, w], np.int64)}

    _, b = next(forebay.Pipeline(plan, forebay.Python(size, columns=["image"])).to_numpy().steps())
    np.testing.assert_array_equal(np.asarray(b["hw"]), [[16, 24]] * 6)


def test_a_writer_and_a_prime_transcode_make_the_same_pixels(tmp_path: Path) -> None:
    spec = writer.Image(forebay.Codec.JPEG, short_side=16, quality=80)
    direct = forebay.ingest.from_loader(str(tmp_path / "direct"), Frames((16, 24)), _schema(spec))
    lossless = forebay.ingest.from_loader(str(tmp_path / "png"), Frames(), _schema(writer.Image()))
    forebay.prime(lossless.dataset, str(tmp_path / "primed"), transcode={"image": spec}, workers=2)
    got = _pixels(forebay.Dataset(str(tmp_path / "primed")))
    assert got.shape[1:] == (3, 16, 24)
    np.testing.assert_array_equal(_pixels(direct.dataset), got)


def test_the_first_image_column_records_its_sizes(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 256, (10 + i, 20 - i, 3), dtype=np.uint8) for i in range(4)]
    with writer.Writer(str(tmp_path / "ds"), {"image": writer.Image(), "label": np.int64}) as w:
        w.write({"image": images, "label": list(range(4))})
    a = forebay.attributes(forebay.Dataset(str(tmp_path / "ds")))
    assert list(np.asarray(a["width"])) == [20 - i for i in range(4)]
    assert list(np.asarray(a["height"])) == [10 + i for i in range(4)]
    # One-size images need no sizing transform: the lane reads the recorded sizes.
    same = [rng.integers(0, 256, (12, 16, 3), dtype=np.uint8) for _ in range(4)]
    with writer.Writer(str(tmp_path / "one"), {"image": writer.Image()}) as w:
        w.write({"image": same})
    plan = forebay.Plan(
        forebay.Dataset(str(tmp_path / "one")), global_batch_size=4, shuffle=forebay.Shuffle.NONE
    )
    _, b = next(forebay.Pipeline(plan, forebay.Image()).to_numpy().steps())
    assert np.asarray(b["image"]).shape == (4, 3, 12, 16)


class Volumes:
    """A map-style dataset of 3D volumes and label maps."""

    def __len__(self) -> int:
        return 3

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng(i)
        image = rng.random((24, 20, 16), dtype=np.float32)
        label = np.zeros((24, 20, 16), np.uint8)
        label[8:16, 6:14, 4:12] = 1 + i % 2
        return {"image": image, "label": label}


def test_volume_columns_write_a_patch_dataset(tmp_path: Path) -> None:
    schema = {"image": writer.Volume(chunk=8), "label": writer.Volume(label=True, chunk=8)}
    ix = forebay.ingest.from_loader(str(tmp_path / "vol"), Volumes(), schema)
    assert ix.rows == 3
    plan = forebay.Plan(
        ix.dataset,
        global_batch_size=4,
        seed=0,
        units=forebay.Boxes(
            size=(8, 8, 8), per_row=2, center=forebay.Foreground("label", fraction=0.5)
        ),
    )
    pipe = forebay.Pipeline(
        plan,
        forebay.Tensor("image", role=forebay.Role.IMAGE),
        forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image"),
    )
    _, b = next(pipe.to_numpy().steps())
    img, lab = np.asarray(b["image"]), np.asarray(b["label"])
    assert img.shape[-3:] == (8, 8, 8) and lab.shape[-3:] == (8, 8, 8)
    # Patches cut from the volumes.
    for k, (row, start) in enumerate(zip(b["row"], np.asarray(b["start"]))):
        d, h, w = (int(x) for x in start)
        vol = Volumes()[int(row)]["image"]
        if 0 <= d and d + 8 <= 24 and 0 <= h and h + 8 <= 20 and 0 <= w and w + 8 <= 16:
            np.testing.assert_array_equal(
                img[k].reshape(8, 8, 8), vol[d : d + 8, h : h + 8, w : w + 8]
            )
    with pytest.raises(ValueError, match="'image' writer.Volume"):
        forebay.ingest.from_loader(
            str(tmp_path / "bad"), Volumes(), {"image": writer.Volume(), "label": writer.Volume()}
        )


def test_token_columns_write_megatron_shards(tmp_path: Path) -> None:
    class Docs:
        def __len__(self) -> int:
            return 30

        def __getitem__(self, i: int) -> dict:
            ids = np.arange(100 * i, 100 * i + 5 + i % 7)
            return {"ids": ids, "mask": (ids % 3 != 0).astype(np.uint8)}

    schema = {"ids": writer.Tokens(forebay.DType.INT32), "mask": writer.LossMask()}
    ix = forebay.ingest.from_loader(str(tmp_path / "tok"), Docs(), schema)
    stream = np.concatenate([Docs()[i]["ids"] for i in range(30)])
    mask = np.concatenate([Docs()[i]["mask"] for i in range(30)])
    plan = forebay.Plan(
        ix.dataset,
        global_batch_size=4,
        shuffle=forebay.Shuffle.NONE,
        units=forebay.TokenWindows(16),
    )
    _, b = next(forebay.Pipeline(plan, forebay.Tokens(loss_mask=True)).to_numpy().steps())
    np.testing.assert_array_equal(np.asarray(b["tokens"])[0], stream[:17])
    np.testing.assert_array_equal(np.asarray(b["loss_mask"])[0], mask[1:17].astype(np.float32))
    with pytest.raises(ValueError, match="layouts of their own"):
        writer.Writer(str(tmp_path / "w"), {"ids": writer.Tokens()})


# --- video and audio columns written from arrays

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="needs the ffmpeg program with libx264"
)


class Clips:
    """Clips of `T` frames whose grey level is `20 * frame + 40 * clip`, with a coloured left
    half."""

    def __init__(self, n: int = 3, frames: int = 12, hw: tuple[int, int] = (32, 48)) -> None:
        self.n, self.frames, self.hw = n, frames, hw

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        h, w = self.hw
        clip = np.zeros((self.frames, h, w, 3), np.uint8)
        for t in range(self.frames):
            clip[t] = 15 * t + 30 * i
        return {"video": clip, "label": i}


@needs_ffmpeg
def test_video_arrays_are_encoded_and_read_by_the_video_lane(tmp_path: Path) -> None:
    schema = {"video": writer.Video(fps=12.0, gop=0.5, crf=10), "label": np.int64}
    ix = forebay.ingest.from_loader(str(tmp_path / "ds"), Clips(), schema)
    assert ix.rows == 3
    ds = forebay.Dataset(str(tmp_path / "ds"))
    assert {"duration_s", "fps", "frames", "width", "height", "video_codec", "label"} <= set(ds[0])
    clips = forebay.Clips(frames=12, align=forebay.Align.KEYFRAME, column="video")
    attrs = forebay.Plan(ds, global_batch_size=3, seed=0, units=clips).attributes().values
    np.testing.assert_array_equal(np.asarray(attrs["frames"]), [12] * 3)
    np.testing.assert_array_equal(np.asarray(attrs["width"]), [48] * 3)
    np.testing.assert_array_equal(np.asarray(attrs["height"]), [32] * 3)
    assert (
        abs(float(attrs["fps"][0]) - 12.0) < 0.1 and abs(float(attrs["duration_s"][0]) - 1.0) < 0.1
    )
    plan = forebay.Plan(ds, global_batch_size=3, seed=0, shuffle=forebay.Shuffle.NONE, units=clips)
    pipe = forebay.Pipeline(plan, forebay.Video("video"))
    _, b = next(pipe.to_numpy().steps())
    v = np.asarray(b["video"])
    assert v.shape == (3, 12, 3, 32, 48)
    rows = np.asarray(b["row"])
    for k, row in enumerate(rows):
        want = np.asarray([15 * t + 30 * row for t in range(12)], float)
        got = v[k].astype(float).mean(axis=(1, 2, 3))
        np.testing.assert_allclose(got, want, atol=6)


@needs_ffmpeg
def test_a_second_video_column_gets_its_index_and_sizes(tmp_path: Path) -> None:
    class Two:
        def __len__(self) -> int:
            return 2

        def __getitem__(self, i: int) -> dict:
            return {
                "a": np.full((4, 16, 16, 3), 50 * i, np.uint8),
                "b": np.full((4, 16, 16, 3), 90, np.uint8),
            }

    spec = writer.Video(fps=4.0, gop=None)
    forebay.ingest.from_loader(str(tmp_path / "ds"), Two(), {"a": spec, "b": spec})
    assert set(forebay.Dataset(str(tmp_path / "ds"))[0]) == {
        "duration_s",
        "fps",
        "frames",
        "video_codec",
        "id",
        "a_width",
        "a_height",
        "b_width",
        "b_height",
    }
    plan = forebay.Plan(
        forebay.Dataset(str(tmp_path / "ds")),
        global_batch_size=2,
        seed=0,
        units=forebay.Clips(frames=4, column="a"),
    )
    pipe = forebay.Pipeline(plan, forebay.Video("a", name="a"), forebay.Video("b", name="b"))
    _, batch = next(pipe.to_numpy().steps())
    assert np.asarray(batch["a"]).shape == (2, 4, 3, 16, 16) and np.asarray(batch["b"]).shape == (
        2,
        4,
        3,
        16,
        16,
    )


@needs_ffmpeg
@pytest.mark.parametrize(
    "bad,message",
    [
        (np.zeros((4, 16, 16, 3), np.float32), "uint8"),
        (np.zeros((4, 16, 16), np.uint8), "(frames, height, width, 3)"),
        (np.zeros((4, 15, 16, 3), np.uint8), "even sides"),
    ],
)
def test_video_arrays_that_do_not_fit_name_the_sample(
    tmp_path: Path, bad: np.ndarray, message: str
) -> None:
    class Bad:
        def __len__(self) -> int:
            return 2

        def __getitem__(self, i: int) -> dict:
            return {"video": np.zeros((4, 16, 16, 3), np.uint8) if i == 0 else bad}

    with pytest.raises(
        ValueError,
        match=rf"(?s)column 'video'.*{message.replace('(', r'\(').replace(')', r'\)')}.*sample 1",
    ):
        forebay.ingest.from_loader(
            str(tmp_path / "ds"), Bad(), {"video": writer.Video(fps=4.0, gop=None)}, check=0
        )


def test_video_needs_fps_and_a_number_gop_to_encode_frames() -> None:
    with pytest.raises(ValueError, match="fps"):
        writer._video_bytes("v", writer.Video(gop=None), np.zeros((2, 16, 16, 3), np.uint8))
    with pytest.raises(ValueError, match="seconds, None or Gop.AUTO"):
        writer._video_bytes(
            "v",
            writer.Video(fps=4.0, gop=forebay.options.Gop.PER_VIDEO),
            np.zeros((2, 16, 16, 3), np.uint8),
        )


@needs_ffmpeg
def test_a_written_video_defaults_to_a_keyframe_every_second(tmp_path: Path) -> None:
    """`Video(fps=)` alone (gop=Gop.AUTO) writes: a keyframe every second, as `gop=1.0`."""
    frames = np.zeros((30, 32, 32, 3), np.uint8)
    frames[:] = np.arange(30, dtype=np.uint8)[:, None, None, None] * 8
    auto = writer._video_bytes("v", writer.Video(fps=10.0), frames)
    assert auto == writer._video_bytes("v", writer.Video(fps=10.0, gop=1.0), frames)
    _, s = _forebay.ingest_bytes(auto)
    assert s["frames"] == 30


@needs_ffmpeg
def test_image_and_video_columns_each_record_their_sizes(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    clips = Clips(n=4, frames=12, hw=(32, 48))
    images = [rng.integers(0, 256, (12, 16, 3), dtype=np.uint8) for _ in range(4)]
    schema = {
        "image": writer.Image(),
        "video": writer.Video(fps=12.0, gop=0.5, crf=10),
        "label": np.int64,
    }
    with writer.Writer(str(tmp_path / "ds"), schema) as w:
        w.write(
            {
                "image": images,
                "video": [clips[i]["video"] for i in range(4)],
                "label": list(range(4)),
            }
        )
    ds = forebay.Dataset(str(tmp_path / "ds"))
    a = forebay.attributes(ds)
    assert "width" not in a and "height" not in a
    assert (
        list(np.asarray(a["image_width"])) == [16] * 4
        and list(np.asarray(a["image_height"])) == [12] * 4
    )
    assert (
        list(np.asarray(a["video_width"])) == [48] * 4
        and list(np.asarray(a["video_height"])) == [32] * 4
    )
    assert list(np.asarray(a["frames"])) == [12] * 4
    assert _forebay.size_columns("image", list(a.keys())) == ("image_width", "image_height")
    assert _forebay.size_columns("video", list(a.keys())) == ("video_width", "video_height")
    assert _forebay.size_columns("media", list(a.keys())) is None
    plan = forebay.Plan(ds, global_batch_size=4, seed=0, shuffle=forebay.Shuffle.NONE)
    # Each lane keeps its column's stored size, checked from that column's own sizes.
    _, b = next(forebay.Pipeline(plan, forebay.Image("image")).to_numpy().steps())
    assert np.asarray(b["image"]).shape == (4, 3, 12, 16)
    np.testing.assert_array_equal(np.asarray(b["image"])[2], images[2].transpose(2, 0, 1))
    clips = forebay.Clips(frames=12, align=forebay.Align.KEYFRAME, column="video")
    pipe = forebay.Pipeline(replace(plan, units=clips), forebay.Video("video"))
    assert abs(float(pipe.plan.attributes().values["duration_s"][0]) - 1.0) < 0.1
    _, v = next(pipe.to_numpy().steps())
    assert np.asarray(v["video"]).shape == (4, 12, 3, 32, 48)
    # The planner's units take the video column's frame size: a centre box of the short side.
    views = forebay.Clips(
        frames=4, align=forebay.Align.EVEN, views=forebay.CenterView(32), column="video"
    )
    pipe = forebay.Pipeline(replace(plan, units=views), forebay.Video("video"))
    assert tuple(pipe._units.box[0]) == (8.0, 0.0, 40.0, 32.0)


def test_size_columns_prefer_the_columns_own() -> None:
    assert _forebay.size_columns("image", ["width", "height", "label"]) == ("width", "height")
    assert _forebay.size_columns("image", ["width", "height", "image_width", "image_height"]) == (
        "image_width",
        "image_height",
    )
    assert _forebay.size_columns("image", ["image_width", "height"]) is None


class Tones:
    """Sine waves of 200 + 100 * i Hz, one second at 16 kHz: a mono float32 array and a stereo int16
    array."""

    def __len__(self) -> int:
        return 3

    def __getitem__(self, i: int) -> dict:
        t = np.arange(16000) / 16000
        wave = np.sin(2 * np.pi * (200 + 100 * i) * t)
        return {"audio": (0.5 * wave).astype(np.float32), "label": i}


@needs_ffmpeg
def test_audio_arrays_are_encoded_losslessly_and_read_by_the_audio_lane(tmp_path: Path) -> None:
    ix = forebay.ingest.from_loader(
        str(tmp_path / "ds"), Tones(), {"audio": writer.Audio(16000), "label": np.int64}
    )
    assert ix.rows == 3
    ds = forebay.Dataset(str(tmp_path / "ds"))
    assert {"duration", "label"} <= set(ds[0])
    plan = forebay.Plan(ds, global_batch_size=3, seed=0, shuffle=forebay.Shuffle.NONE)
    durations = plan.attributes().values["duration"]
    np.testing.assert_allclose(np.asarray(durations), [1.0] * 3, atol=0.01)
    _, b = next(forebay.Pipeline(plan, forebay.Audio(rate=16000)).to_numpy().steps())
    a = np.asarray(b["audio"]).reshape(3, -1)
    assert a.shape[1] >= 16000 and list(np.asarray(b["length"])) == [16000] * 3
    for k, row in enumerate(np.asarray(b["row"])):
        want = Tones()[int(row)]["audio"]
        # (float32 is quantised to 16 bits: within half a step)
        np.testing.assert_allclose(a[k, :16000], want, atol=1 / 32768)


@needs_ffmpeg
def test_int16_stereo_audio_round_trips_exactly(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    pcm = rng.integers(-20000, 20000, (2, 8000), dtype=np.int16)

    class One:
        def __len__(self) -> int:
            return 1

        def __getitem__(self, i: int) -> dict:
            return {"audio": pcm}

    forebay.ingest.from_loader(str(tmp_path / "ds"), One(), {"audio": writer.Audio(8000)})
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=1, seed=0)
    _, b = next(forebay.Pipeline(plan, forebay.Audio(rate=8000, mono=False)).to_numpy().steps())
    got = np.asarray(b["audio"])[0]
    np.testing.assert_array_equal(np.rint(got * 32768).astype(np.int16), pcm)


@needs_ffmpeg
@pytest.mark.parametrize(
    "bad,message",
    [
        (np.zeros(100, np.float64), "int16 or float32"),
        (np.zeros((2, 3, 100), np.float32), "int16 or float32"),
    ],
)
def test_audio_arrays_that_do_not_fit_name_the_sample(
    tmp_path: Path, bad: np.ndarray, message: str
) -> None:
    class Bad:
        def __len__(self) -> int:
            return 2

        def __getitem__(self, i: int) -> dict:
            return {"audio": np.zeros(100, np.float32) if i == 0 else bad}

    with pytest.raises(ValueError, match=rf"column 'audio'.*{message}.*sample 1"):
        forebay.ingest.from_loader(
            str(tmp_path / "ds"), Bad(), {"audio": writer.Audio(8000)}, check=0
        )


def test_audio_rejects_a_bad_rate_and_codec() -> None:
    with pytest.raises(ValueError, match="rate"):
        writer.Audio(0)
    with pytest.raises(TypeError):
        writer.Audio(8000, codec="flac")  # type: ignore[arg-type]


@needs_ffmpeg
def test_media_in_memory_indexes_as_its_file(tmp_path: Path) -> None:
    video = writer._video_bytes("v", writer.Video(fps=12.0, gop=0.5), Clips()[1]["video"])
    audio = writer._audio_bytes("a", writer.Audio(16000), Tones()[0]["audio"])
    for name, data in (("v.mp4", video), ("a.flac", audio)):
        (tmp_path / name).write_bytes(data)
        assert _forebay.ingest_bytes(data) == _forebay.ingest(str(tmp_path / name))
    with pytest.raises(RuntimeError, match="in memory"):
        _forebay.ingest_bytes(b"not media")
