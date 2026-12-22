"""The image engine's delivery thread: native `Augment` gives the Python path's batches."""

import os

import numpy as np
import pytest

import forebay
from forebay.augment import Augment

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not os.environ.get("FOREBAY_GPU_TESTS"), reason="needs a GPU (FOREBAY_GPU_TESTS=1)"
)

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIZING = (forebay.RandomResizedCrop(64), forebay.HFlip())


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    from PIL import Image

    root = tmp_path_factory.mktemp("delivery")
    rng = np.random.default_rng(0)
    (root / "images").mkdir()
    for i in range(40):
        low = rng.integers(0, 255, (6, 8, 3), np.uint8)
        im = Image.fromarray(low).resize((120 + i, 90 + i % 7), Image.Resampling.BICUBIC)
        im.save(root / "images" / f"{i:03}.jpg")
    forebay.index.files(str(root / "ds"), str(root / "images" / "*.jpg"))
    return str(root / "ds")


def pipe(dataset_dir, *ops, native=True, zero=False, maps=(), **plan):
    plan = {"global_batch_size": 8, "seed": 3, **plan}
    p = forebay.Pipeline(forebay.Plan(forebay.Dataset(dataset_dir), **plan), forebay.Image())
    p = p.transform(*SIZING, *ops)
    for f in maps:
        p = p.map(f)
    failures = {"on_failure": forebay.OnFailure.ZERO} if zero else {}
    p = p.to_torch("cuda:0", **failures)
    if not native:
        object.__setattr__(p, "_native_stage", lambda: None)
    return p


def batches(p, epochs=(0, 1)):
    return [b for e in epochs for _, b in p.epoch(e)]


def assert_same(got, want):
    assert len(got) == len(want) > 0
    for g, w in zip(got, want):
        assert g.keys() == w.keys()
        for k in g:
            if isinstance(g[k], torch.Tensor):
                assert g[k].dtype == w[k].dtype and torch.equal(g[k], w[k]), k
            else:
                np.testing.assert_array_equal(g[k], w[k], err_msg=k)


NORM = forebay.Normalize(MEAN, STD)


@pytest.mark.parametrize(
    "ops",
    [
        (NORM,),
        (forebay.ColorJitter(0.4, 0.4, 0.4, 0.1), NORM, forebay.RandomErasing(0.5)),
        (forebay.RandAugment(2, 9), NORM),
    ],
    ids=["normalize", "photometric", "randaugment"],
)
@pytest.mark.parametrize(
    "plan",
    [{}, {"last": forebay.Last.PARTIAL, "global_batch_size": 12}, {"draws": forebay.Draws.PER_ROW}],
    ids=["default", "partial", "per-row"],
)
def test_the_batches_are_those_of_the_python_path(dataset_dir, ops, plan):
    p = pipe(dataset_dir, *ops, **plan)
    assert isinstance(p._maps[0], Augment) and p._native_stage() is not None
    assert_same(batches(p), batches(pipe(dataset_dir, *ops, native=False, **plan)))


def test_a_map_after_the_stage_gets_its_output(dataset_dir):
    def half(b):
        return {**b, "half": b["image"] / 2}

    got = batches(pipe(dataset_dir, NORM, maps=[half]))
    assert_same(got, batches(pipe(dataset_dir, NORM, maps=[half], native=False)))
    assert got[0]["image"].dtype == torch.float32


def test_a_pipeline_of_built_in_stages_starts_no_python_threads(dataset_dir):
    import threading

    before = set(threading.enumerate())
    it = pipe(dataset_dir, NORM).epoch(0)
    next(it)
    assert set(threading.enumerate()) == before
    it.close()


def test_resources_count_the_buffers_the_engine_gets(dataset_dir):
    p = pipe(dataset_dir, NORM)
    left, _ = p._image_run([])
    assert left._max_batches_out == p._lanes_max_batches_out() == 8


def test_the_state_is_that_of_the_batches_taken(dataset_dir):
    p = pipe(dataset_dir, NORM)
    want = batches(p, (0,))
    p = pipe(dataset_dir, NORM)
    it = p.epoch(0)
    next(it), next(it)
    state = p.state_dict()
    it.close()
    q = pipe(dataset_dir, NORM)
    q.load_state_dict(state)
    assert_same([b for _, b in q.epoch(0)], want[2:])


def test_held_batches_keep_their_pixels(dataset_dir):
    it = iter(pipe(dataset_dir, NORM))
    held = [next(it)[1]["image"] for _ in range(12)]
    copies = [h.clone() for h in held]
    for _ in range(12):
        next(it)
    assert all(torch.equal(h, c) for h, c in zip(held, copies))


def test_closing_early_and_often_ends_the_thread(dataset_dir):
    for taken in range(6):
        it = iter(pipe(dataset_dir, NORM))
        for _ in range(taken):
            next(it)
        it.close()


def test_a_python_order_and_the_thread_do_not_wait_for_each_other(dataset_dir):
    order = forebay.Order(lambda epoch, rng, attrs: rng.permutation(40))
    a = batches(pipe(dataset_dir, NORM, order=order), range(6))
    b = batches(pipe(dataset_dir, NORM, order=order, native=False), range(6))
    assert_same(a, b)


def test_a_failed_step_raises_its_own_error(dataset_dir, tmp_path):
    import shutil

    shutil.copytree(f"{dataset_dir}/../images", tmp_path / "images")
    for f in (tmp_path / "images").iterdir():
        f.write_bytes(b"\xff\xd8\xff nothing")
    forebay.index.files(str(tmp_path / "ds"), str(tmp_path / "images" / "*.jpg"))
    errors = []
    for native in (True, False):
        p = pipe(str(tmp_path / "ds"), NORM, native=native)
        with pytest.raises(Exception) as e:
            next(iter(p))
        errors.append((type(e.value), str(e.value)))
    assert errors[0] == errors[1]


def test_crops_of_unread_images_are_drawn_for_the_size_the_decoder_makes(
    dataset_dir, tmp_path, monkeypatch
):
    import shutil

    shutil.copytree(f"{dataset_dir}/../images", tmp_path / "images")
    (tmp_path / "images" / "003.jpg").write_bytes(b"\xff\xd8\xff nothing")
    with pytest.warns(UserWarning, match="no readable header"):
        forebay.index.files(str(tmp_path / "ds"), str(tmp_path / "images" / "*.jpg"))
    # As an annotation set with the images' width and height gives them.
    sizes = (np.full(40, 130, np.int64), np.full(40, 95, np.int64))
    monkeypatch.setattr("forebay.annotations.set_sizes", lambda ds, column: sizes)
    ops = (forebay.RandomScaleCrop((32, 48)), NORM)
    out = []
    for native in (True, False):
        p = pipe(str(tmp_path / "ds"), *ops, native=native, zero=True)
        assert (p._native_stage() is not None) is native
        out.append(batches(p, (0,)))
    assert_same(*out)
    assert out[0][0]["image"].shape[-2:] == (32, 48)
    crops = np.concatenate([np.asarray(b["crop"].cpu()) for b in out[0]])
    assert np.isfinite(crops).all()


def test_explain_names_the_stage(dataset_dir):
    p = pipe(dataset_dir, NORM)
    batches(p, range(3))
    assert "Augment" in str(p.explain())
