"""Mistakes that would train on wrong data, or stop a run without a reason, are refused by name."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

import forebay
from forebay.errors import CheckFailed

N = 16


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> forebay.Dataset:
    from PIL import Image

    d = tmp_path_factory.mktemp("targets")
    rows = []
    for i in range(N):
        px = np.zeros((64, 64, 3), np.uint8)
        px[8 : 20 + i, 10:40] = 255
        Image.fromarray(px).save(d / f"{i}.png")
        Image.fromarray((px[..., 0] > 0).astype(np.uint8)).save(d / f"m{i}.png")
        box = [10, 8, 40, 20 + i]
        rows.append(
            dict(
                image=f"{i}.png",
                mask=f"m{i}.png",
                boxes=[box] * (1 + i % 2),
                cls=[1] * (1 + i % 2),
                label=i % 10,
                caption=f"caption {i}",
            )
        )
    f = forebay.index.File()
    return forebay.index.table(
        d / "ds", rows, root_dir=d, file_columns={"image": f, "mask": f}
    ).dataset


def _plan(ds: forebay.Dataset, batch: int = 8, **kw: Any) -> forebay.Plan:
    return forebay.Plan(ds, global_batch_size=batch, seed=0, **kw)


MASK = dict(role=forebay.Role.MASK, belongs_to="image")


def _targets() -> list[Any]:
    return [
        forebay.Image(),
        forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=3),
        forebay.Tensor("cls", belongs_to="boxes", pad=3),
        forebay.Fields("label"),
    ]


def _labelled(ds: forebay.Dataset) -> forebay.Pipeline:
    return forebay.Pipeline(_plan(ds), forebay.Image(), forebay.Fields("label"))


# Targets that a stage would leave behind


@pytest.mark.parametrize("op", sorted(forebay.randaugment.GEOMETRIC))
def test_randaugment_refuses_to_move_an_image_without_its_targets(
    ds: forebay.Dataset, op: str
) -> None:
    pipe = forebay.Pipeline(_plan(ds), *_targets())
    with pytest.raises(ValueError, match=rf"RandAugment's {op} .*'boxes' \(BOXES\).*COLOR"):
        pipe.transform(forebay.RandAugment(ops=(op, "ColorIncreasing")))


def test_randaugment_colour_ops_keep_the_targets_right(ds: forebay.Dataset) -> None:
    pipe = forebay.Pipeline(_plan(ds), *_targets(), forebay.Image("mask", **MASK))
    ra = forebay.RandAugment(ops=forebay.randaugment.COLOR)
    out = pipe.transform(forebay.RandomResizedCrop(32), forebay.HFlip(), ra).to_numpy()
    plain = pipe.transform(forebay.RandomResizedCrop(32), forebay.HFlip()).to_numpy()
    a, b = out.batch_at(0), plain.batch_at(0)
    assert np.array_equal(a["boxes"], b["boxes"]) and np.array_equal(a["mask"], b["mask"])


def test_randaugment_without_targets_takes_every_op(ds: forebay.Dataset) -> None:
    _labelled(ds).transform(forebay.Resize((32, 32)), forebay.RandAugment()).to_numpy().batch_at(0)


def test_a_target_that_a_map_makes_after_randaugment_is_fine(ds: forebay.Dataset) -> None:
    def add(b: dict[str, Any]) -> dict[str, Any]:
        return {**b, "points": np.zeros((8, 4, 2), np.float32)}

    target = {"points": forebay.Target(forebay.Role.POINTS, belongs_to="image")}
    pipe = _labelled(ds).transform(forebay.Resize((32, 32)), forebay.RandAugment())
    pipe.map(add, targets=target)
    with pytest.raises(ValueError, match="'points'"):
        _labelled(ds).map(add, targets=target).transform(forebay.RandAugment())


def test_mosaic_refuses_a_mask(ds: forebay.Dataset) -> None:
    size = forebay.ResizeShortestEdge(64, max_size=64, divisibility=64)
    m = forebay.Mosaic(64)
    forebay.Pipeline(_plan(ds), *_targets()).transform(size).mosaic(m)
    pipe = forebay.Pipeline(_plan(ds), *_targets(), forebay.Image("mask", **MASK)).transform(size)
    with pytest.raises(ValueError, match=r"mosaic would change 'image' and leave 'mask' \(MASK\)"):
        pipe.mosaic(m)


@pytest.mark.parametrize("alphas", [(0.0, 1.0), (0.8, 0.0)])
def test_mixup_refuses_targets(ds: forebay.Dataset, alphas: tuple[float, float]) -> None:
    mix = forebay.Mixup(num_classes=10, mixup_alpha=alphas[0], cutmix_alpha=alphas[1])
    pipe = forebay.Pipeline(_plan(ds), *_targets()).transform(forebay.Resize((32, 32)))
    with pytest.raises(ValueError, match=r"mixup would change 'image' and leave 'boxes'"):
        pipe.mixup(mix)


# Labels and Mixup's classes


def test_mixup_refuses_labels_past_num_classes(ds: forebay.Dataset) -> None:
    pipe = _labelled(ds).transform(forebay.Resize((32, 32)))
    bad = pipe.mixup(forebay.Mixup(num_classes=5)).to_numpy()
    with pytest.raises(ValueError, match=r"num_classes=5.*from 0 to 9, and 9 is not a class"):
        bad.batch_at(0)
    with pytest.raises(CheckFailed, match="labels do not fit Mixup"):
        bad.check()
    good = pipe.mixup(forebay.Mixup(num_classes=10)).to_numpy()
    good.check()
    np.testing.assert_allclose(good.batch_at(0)["target"].sum(1), 1, atol=1e-5)


def test_mixup_checks_only_the_rows_the_plan_keeps(ds: forebay.Dataset) -> None:
    plan = _plan(ds, 4, where="label < 5")
    pipe = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    pipe.mixup(forebay.Mixup(num_classes=5)).to_numpy().batch_at(0)


def test_mixup_leaves_labels_that_a_map_may_change(ds: forebay.Dataset) -> None:
    def remap(b: dict[str, Any]) -> dict[str, Any]:
        return {**b, "label": b["label"] % 5}

    pipe = _labelled(ds).map(remap).mixup(forebay.Mixup(num_classes=5))
    np.testing.assert_allclose(pipe.to_numpy().batch_at(0)["target"].sum(1), 1, atol=1e-5)


# Settings


@pytest.mark.parametrize(
    "make",
    [
        lambda: forebay.Normalize(std=(1, 0, 1)),
        lambda: forebay.Normalize(mean=(0.5,), std=(0.5, 0.5, 0.5)),
        lambda: forebay.Normalize(mean=(float("nan"), 0, 0)),
        lambda: forebay.ColorJitter(brightness=-1),
        lambda: forebay.ColorJitter(contrast=-0.1),
        lambda: forebay.RandomGamma((2.0, 1.0)),
        lambda: forebay.RandomGamma(((0.5, 1.0), (-1.0, 1.0))),
        lambda: forebay.GaussianBlur(3, sigma=(0.0, 1.0)),
        lambda: forebay.BoxBlur((5, 1)),
        lambda: forebay.RandomNoise((-0.1, 0.5)),
        lambda: forebay.RandomErasing(scale=(0.5, 0.1)),
        lambda: forebay.RandomErasing(ratio=(0.0, 1.0)),
        lambda: forebay.Occlude(size=(9, 3)),
        lambda: forebay.RandomResizedCrop(8, scale=(1.0, 0.1)),
        lambda: forebay.RandomResizedCrop(8, ratio=(0.0, 1.0)),
        lambda: forebay.RandomScaleCrop((8, 8), scale=(0.6, -0.2)),
        lambda: forebay.RandomScaleCrop((8, 8), stretch=-1),
        lambda: forebay.RandomAffine(translate=(-0.1, 0)),
        lambda: forebay.RandomAffine(scale=(0.0, 1.0)),
        lambda: forebay.RandomAffine((10, -10)),
        lambda: forebay.RandAugment(m=-1),
        lambda: forebay.RandAugment(mstd=float("nan")),
        lambda: forebay.Mosaic(scale=1.5),
        lambda: forebay.Mosaic(degrees=-5),
        lambda: forebay.Heatmaps(sigma=0),
        lambda: forebay.Heatmaps(stride=0),
        lambda: forebay.Mixup(num_classes=2, mixup_alpha=-1),
        lambda: forebay.Mixup(num_classes=2, mixup_alpha=0, cutmix_alpha=0),
    ],
)
def test_impossible_settings_are_refused(make: Any) -> None:
    with pytest.raises(ValueError):
        make()


def test_settings_at_their_limits_are_taken() -> None:
    forebay.ColorJitter(brightness=2.0)
    forebay.RandAugment(mstd=float("inf"))
    forebay.RandomScaleCrop((8, 8), scale=(-0.2, 0.6))
    forebay.RandomAffine(scale=0.1, dist=forebay.Dist.NORMAL)
    forebay.Normalize((0, 0, 0), (1, 1, 1))
    forebay.BoxBlur((0, 0))


def test_a_plan_checks_its_batch_and_filter_as_it_is_made(ds: forebay.Dataset) -> None:
    with pytest.raises(ValueError, match="global_batch_size 10 is not divisible by world_size 4"):
        _plan(ds, 10, world_size=4, rank=0)
    with pytest.raises(ValueError, match="is not a Python expression"):
        _plan(ds, where="label = 3")


# check()


def test_check_names_a_missing_field_and_text(ds: forebay.Dataset) -> None:
    pipe = forebay.Pipeline(_plan(ds), forebay.Fields("lable"), forebay.Text("captoin"))
    with pytest.raises(CheckFailed) as e:
        pipe.check()
    assert "unknown attribute 'lable'" in str(e.value) and "no column 'captoin'" in str(e.value)
    forebay.Pipeline(_plan(ds), forebay.Fields("label"), forebay.Text("caption")).check()


def test_check_says_when_memory_is_short(
    ds: forebay.Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    from forebay import resources

    pipe = _labelled(ds).transform(forebay.Resize((32, 32)))
    monkeypatch.setattr(resources, "available_ram_bytes", lambda: 1 << 20)
    with pytest.raises(CheckFailed, match=r"not enough host memory.*needs .* to start"):
        pipe.check()


def test_a_loop_refuses_page_locked_buffers_that_do_not_fit(
    ds: forebay.Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    from forebay import resources

    pipe = _labelled(ds)
    use = resources.Use(
        "image", "staging regions", resources.Place.PINNED, 1 << 34, True, "image.staging_buffers"
    )
    monkeypatch.setattr(resources, "_up_front", lambda pipe: [use])
    monkeypatch.setattr(resources, "available_ram_bytes", lambda: 1 << 33)
    with pytest.raises(MemoryError, match=r"needs 17\.18 GB.*image\.staging_buffers"):
        resources.refuse_short(pipe)
    monkeypatch.setattr(resources, "available_ram_bytes", lambda: 1 << 35)
    resources.refuse_short(pipe)


# Resuming


def test_other_transforms_and_a_state_without_its_plan_warn(ds: forebay.Dataset) -> None:
    def pipe(size: int) -> forebay.Pipeline:
        return _labelled(ds).transform(forebay.Resize((size, size))).to_numpy()

    a = pipe(32)
    next(a.steps())
    state = a.state_dict()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pipe(32).load_state_dict(state)
        # (states of an earlier version have no stages)
        pipe(32).load_state_dict({k: v for k, v in state.items() if k != "stages"})
    with pytest.warns(UserWarning, match=r"other transforms.*Resize\(size=\(32.*Resize\(size=\(16"):
        pipe(16).load_state_dict(state)
    with pytest.warns(UserWarning, match=r"no 'plan'.*step 3 without checking"):
        pipe(32).load_state_dict({"step": 3})


# Smaller surprises


@pytest.mark.parametrize("ops", [(forebay.HFlip(1.0),), (forebay.RandomAffine((30, 30)),)])
def test_padded_boxes_stay_zero(ds: forebay.Dataset, ops: tuple[Any, ...]) -> None:
    pipe = forebay.Pipeline(_plan(ds), *_targets()).transform(forebay.Resize((64, 64)), *ops)
    b = pipe.to_numpy().batch_at(0)
    n = b["boxes_len"]
    assert set(n.tolist()) == {1, 2}
    for i in range(8):
        assert not b["boxes"][i, n[i] :].any() and (b["boxes"][i, : n[i], 2:] > 0).all()


def test_uneven_results_of_a_python_function_name_the_key_and_sample(ds: forebay.Dataset) -> None:
    def shapes(s: Any) -> dict[str, Any]:
        return {"x": np.zeros(3), "pts": np.zeros((2 + s["row"] % 2, 2))}

    def keys(s: Any) -> dict[str, Any]:
        return {"x": 1} if s["row"] % 2 else {"x": 1, "y": 2}

    plan = _plan(ds, shuffle=forebay.Shuffle.NONE)
    with pytest.raises(
        ValueError, match=r"\['pts'\].*\(2, 2\) for sample 0, \(3, 2\) for sample 1"
    ):
        forebay.Pipeline(plan, forebay.Python(shapes, columns=[])).to_numpy().batch_at(0)
    with pytest.raises(ValueError, match=r"sample 1 of the step has no \['y'\]"):
        forebay.Pipeline(plan, forebay.Python(keys, columns=[])).to_numpy().batch_at(0)


def test_images_read_as_audio_log_no_lines_of_the_parser(ds: forebay.Dataset) -> None:
    seen: list[Any] = []
    forebay.log.set_sink(seen.append)
    try:
        with pytest.raises(Exception):
            forebay.Pipeline(_plan(ds), forebay.Audio("image")).to_numpy().batch_at(0)
    finally:
        forebay.log.set_sink(forebay.log.Stderr())
    assert not [r for r in seen if "symphonia" in str(r)]
