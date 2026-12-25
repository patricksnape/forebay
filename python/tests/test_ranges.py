"""Numbers are checked where they are given, by a message that names the argument."""

import dataclasses
import functools

import numpy as np
import pytest

import forebay
from forebay import text, tuning, writer

T = tuning

PROBABILITIES = [
    (forebay.HFlip, "p"),
    (forebay.VFlip, "p"),
    (forebay.RandomAffine, "p"),
    (forebay.ColorJitter, "p"),
    (forebay.ColorJitter, "asymmetric"),
    (forebay.RandomGrayscale, "p"),
    (forebay.RandomGamma, "p"),
    (forebay.GaussianBlur, "p"),
    (forebay.BoxBlur, "p"),
    (forebay.RandomNoise, "p"),
    (forebay.RandomSolarize, "p"),
    (forebay.RandomErasing, "p"),
    (forebay.Occlude, "p"),
    (forebay.RandAugment, "p"),
    (forebay.Mosaic, "p"),
    (forebay.Mosaic, "fliplr"),
    (forebay.Mixup, "prob"),
    (forebay.Mixup, "switch_prob"),
    (forebay.Mixup, "label_smoothing"),
    (text.TagDropout, "p"),
    (text.CaptionDropout, "p"),
]


@pytest.mark.parametrize(("spec", "name"), PROBABILITIES)
def test_a_probability_is_from_0_to_1(spec, name):
    if spec is forebay.Mixup:
        spec = functools.partial(spec, num_classes=10)
        spec.__name__ = "Mixup"
    for ok in (0, 1, 0.5, np.float32(0.25)):
        assert getattr(spec(**{name: ok}), name) == ok
    for bad in (-0.1, 1.5, 50, float("nan")):
        with pytest.raises(ValueError, match=rf"{spec.__name__}\({name}=\): from 0 to 1"):
            spec(**{name: bad})
    with pytest.raises(TypeError, match=rf"{spec.__name__}\({name}=\): a number, not str"):
        spec(**{name: "0.5"})


def test_random_scale_crop_checks_both_probabilities():
    for name in ("p", "stretch_p"):
        with pytest.raises(ValueError, match=rf"RandomScaleCrop\({name}=\)"):
            forebay.RandomScaleCrop((8, 8), **{name: 2})


#: Knobs where 0 means none, or no limit.
ZERO = {
    "prefetch", "coalesce_kb", "cache_mb", "staging_mb", "gpu_huffman_px", "gpu_pool_mb",
    "cpu_decode_nice", "hybrid_extra_mb", "pinned_mb", "decoded_pool_mb", "workers",
}  # fmt: skip
NOT_NUMBERS = {"placement", "inline_first", "cache_store", "cache_dir", "cache_prefetch", "retry"}


def _knobs():
    for section in (*tuning.SECTIONS.values(), T.Text):
        for f in dataclasses.fields(section):
            if f.name not in NOT_NUMBERS:
                yield section, f.name


@pytest.mark.parametrize(("section", "knob"), list(_knobs()))
def test_every_number_of_a_tuning_is_checked(section, knob):
    where = rf"forebay\.tuning\.{section.__name__}\({knob}=\)"
    with pytest.raises(ValueError, match=where):
        section(**{knob: -1})
    if knob in ZERO:
        section(**{knob: 0})
    else:
        with pytest.raises(ValueError, match=where):
            section(**{knob: 0})
    with pytest.raises(TypeError, match=where):
        section(**{knob: "4"})


def test_a_knob_set_by_name_is_checked_too():
    with pytest.raises(ValueError, match=r"Loader\(threads=\): 1 or more, not 0"):
        forebay.Tuning().with_knob("loader.threads", 0)


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: writer.Tensor("flaot32", (4,)), r"Tensor\(dtype=\).*'flaot32'"),
        (lambda: writer.Tensor(str, (4,)), r"Tensor\(dtype=\)"),
        (lambda: writer.Tensor(np.float32, (4, -1)), r"Tensor\(shape=\): 1 or more"),
        (lambda: writer.Tensor(np.float32, (4, 2.5)), r"Tensor\(shape=\): a whole number"),
        (lambda: writer.List("nope"), r"List\(dtype=\)"),
        (lambda: writer.Image(quality=101), r"Image\(quality=\): from 1 to 100"),
        (lambda: writer.Image(short_side=0), r"Image\(short_side=\)"),
        (lambda: writer.Image(chunk_kb=0), r"Image\(chunk_kb=\)"),
        (lambda: writer.Video(fps=0), r"Video\(fps=\)"),
        (lambda: writer.Video(crf=52), r"Video\(crf=\): from 0 to 51"),
        (lambda: writer.Video(gop=-1.0), r"Video\(gop=\)"),
        (lambda: writer.Video(workers=0), r"Video\(workers=\)"),
        (lambda: writer.Video(candidates=(1.0, 0.0)), r"Video\(candidates=\)"),
        (lambda: writer.Volume(chunk=0), r"Volume\(chunk=\)"),
        (lambda: writer.Writer("unused", {}, group_rows=0), r"Writer\(group_rows=\)"),
    ],
)
def test_the_schema_of_a_writer_is_checked(make, match):
    with pytest.raises((TypeError, ValueError), match=match):
        make()


def test_blur_and_hue_are_checked_when_made():
    with pytest.raises(ValueError, match=r"GaussianBlur\(kernel_size=\): an odd number, not 4"):
        forebay.GaussianBlur(4)
    with pytest.raises(ValueError, match=r"ColorJitter\(hue=\): from 0 to 0.5"):
        forebay.ColorJitter(hue=0.6)
