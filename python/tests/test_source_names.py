"""Each source delivers its output under its name (`name=`), and `forebay.Text` reads a column of text.

A named source's batches are the default pipeline's with the keys renamed: its key, the keys derived from it
(lengths, offsets, null masks) and its per-camera copies, before any stage, so transforms and maps take the names.
Two sources that would deliver one key raise when the pipeline is made."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay.keys import length_of, tokens_of

N = 12


def _dataset(tmp_path: Path) -> forebay.Dataset:
    rng = np.random.default_rng(0)
    path = str(tmp_path / "ds")
    writer.write(
        path,
        {
            "image": writer.Image(),
            "mask": writer.Image(),
            "vec": writer.Tensor(forebay.DType.FLOAT32, (3,)),
            "pts": writer.Tensor(forebay.DType.FLOAT32, (None, 2)),
            "label": np.int64,
            "caption": writer.Text(),
        },
        [
            {
                "image": [rng.integers(0, 256, (16, 20, 3), np.uint8) for _ in range(N)],
                "mask": [rng.integers(0, 4, (16, 20), np.uint8) for _ in range(N)],
                "vec": [np.arange(3, dtype=np.float32) + i for i in range(N)],
                "pts": [np.full((i % 3 + 1, 2), i, np.float32) for i in range(N)],
                "label": np.arange(N, dtype=np.int64),
                "caption": [f"caption {i}" for i in range(N)],
            }
        ],
    )
    return forebay.Dataset(path)


def _first(pipe: forebay.Pipeline) -> dict:
    _, b = next(iter(pipe.to_numpy()))
    return b


def _plan(ds: forebay.Dataset) -> forebay.Plan:
    return forebay.Plan(ds, global_batch_size=4, seed=3)


def test_named_sources_deliver_the_default_batches_under_their_names(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    plain = _first(
        forebay.Pipeline(
            _plan(ds),
            forebay.Image(),
            forebay.Tensor("vec"),
            forebay.Tensor("pts", pad=3),
            forebay.Fields("label"),
            forebay.Bytes("mask"),
        )
    )
    named = _first(
        forebay.Pipeline(
            _plan(ds),
            forebay.Image(name="rgb"),
            forebay.Tensor("vec", name="v"),
            forebay.Tensor("pts", pad=3, name="points"),
            forebay.Fields("label", name="y"),
            forebay.Bytes("mask", name="raw"),
        )
    )
    pairs = {
        "image": "rgb",
        "vec": "v",
        "pts": "points",
        length_of("pts"): length_of("points"),
        "label": "y",
        "mask": "raw",
    }
    assert set(named) == {pairs.get(k, k) for k in plain}
    for k, v in plain.items():
        a, b = np.asarray(v), np.asarray(named[pairs.get(k, k)])
        assert a.shape == b.shape and (a == b).all(), k


def test_transforms_and_followers_take_the_names(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    ops = (forebay.RandomResizedCrop(12), forebay.HFlip())

    def run(image: str, mask: str) -> dict:
        srcs = (
            forebay.Image(name=image if image != "image" else None),
            forebay.Image(
                "mask",
                role=forebay.Role.MASK,
                belongs_to=image,
                name=mask if mask != "mask" else None,
            ),
        )
        return _first(forebay.Pipeline(_plan(ds), *srcs).transform(*ops, columns=[image]))

    plain, named = run("image", "mask"), run("rgb", "seg")
    assert np.array_equal(plain["image"], named["rgb"]) and np.array_equal(
        plain["mask"], named["seg"]
    )
    assert np.array_equal(plain["crop"], named["crop"])


def test_two_sources_of_one_key_raise_when_the_pipeline_is_made(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    with pytest.raises(
        ValueError, match="both deliver batch key 'label': give one of them a name="
    ):
        forebay.Pipeline(_plan(ds), forebay.Tensor("vec", name="label"), forebay.Fields("label"))
    with pytest.raises(ValueError, match="both deliver batch key 'video'"):
        forebay.Pipeline(
            forebay.Plan(ds, global_batch_size=4, units=forebay.Clips(frames=2)),
            forebay.Video("a"),
            forebay.Video("b"),
        )
    with pytest.raises(ValueError, match="name= is the key of one column"):
        forebay.Fields("label", "vec", name="x")
    with pytest.raises(ValueError, match="a key forebay writes"):
        forebay.Pipeline(_plan(ds), forebay.Tensor("vec", name="position")).to_numpy()


def test_text_reads_each_samples_row(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    tok = lambda texts: np.asarray([[len(t), int(t.split()[-1])] for t in texts], np.int64)  # noqa: E731
    pipe = forebay.Pipeline(
        _plan(ds), forebay.Fields("label"), forebay.Text("caption", tokenizer=tok)
    )
    b = _first(pipe)
    assert b["caption"] == [f"caption {r}" for r in b["row"]]
    assert np.array_equal(b[tokens_of("caption")][:, 1], b["label"])
    named = _first(
        forebay.Pipeline(
            _plan(ds), forebay.Text("caption", forebay.text.CaptionDropout(1.0, "x"), name="txt")
        )
    )
    assert named["txt"] == ["x"] * 4 and "caption" not in named
    # (a tokenizer written in Python declares nothing; the strings are declared, one per sample)
    out = pipe._outputs()
    assert "caption" in out and tokens_of("caption") not in out


def test_text_beside_a_sizing_transform(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    b = _first(
        forebay.Pipeline(_plan(ds), forebay.Image(), forebay.Text("caption")).transform(
            forebay.Resize((8, 8))
        )
    )
    assert np.asarray(b["image"]).shape == (4, 3, 8, 8) and b["caption"] == [
        f"caption {r}" for r in b["row"]
    ]


def test_derived_keys_join_their_key_with_an_underscore() -> None:
    from forebay.keys import ImageKey, VideoKey, camera_key, field_of, meta_of

    assert camera_key("cam0", VideoKey.FRAME) == "cam0_frame"
    assert (
        meta_of("rgb", ImageKey.CROP) == "rgb_crop" and meta_of("rgb", ImageKey.FLIP) == "rgb_flip"
    )
    assert field_of("cloud", "intensity") == "cloud_intensity"


def test_a_second_image_delivers_its_crop_and_flip_under_its_name(tmp_path: Path) -> None:
    from forebay.keys import ImageKey, meta_of

    ds = _dataset(tmp_path)
    pipe = forebay.Pipeline(_plan(ds), forebay.Image(), forebay.Image("mask", name="m")).transform(
        forebay.RandomResizedCrop(8), forebay.HFlip(), columns=["image", "m"]
    )
    b = _first(pipe)
    assert {"crop", "flip", meta_of("m", ImageKey.CROP), meta_of("m", ImageKey.FLIP)} <= set(b)


def test_a_derived_key_that_is_a_column_of_the_dataset_raises_naming_both(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    path = str(tmp_path / "clash")
    writer.write(
        path,
        {"image": writer.Image(), "other": writer.Image(), "other_crop": np.int64},
        [
            {
                "image": [rng.integers(0, 256, (16, 20, 3), np.uint8) for _ in range(N)],
                "other": [rng.integers(0, 256, (16, 20, 3), np.uint8) for _ in range(N)],
                "other_crop": np.arange(N, dtype=np.int64),
            }
        ],
    )
    ds = forebay.Dataset(path)
    with pytest.raises(ValueError, match="'other_crop', which is also a column of the dataset"):
        forebay.Pipeline(_plan(ds), forebay.Image(), forebay.Image("other"))
    named = forebay.Pipeline(
        _plan(ds), forebay.Image(), forebay.Image("other", name="b")
    )  # (b_crop: no clash)
    assert "b_crop" in _first(named)
