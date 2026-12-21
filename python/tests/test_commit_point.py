"""A batch counts as delivered only when the caller receives it.

Its progress (the step and stream position `state_dict()` saves) and the delivery counters of
`stats()` change together, right before the batch is yielded, after its maps, conversion and failure
checks. A batch that fails on the way (a `.map` that raises, a failure limit exceeded) leaves the
checkpoint naming its step, so a pipeline resumed from it delivers that step next, with the same
samples and draws."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay.tuning import Loader

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

MODES = [("steps", 0), ("steps", 2), ("epoch", 0), ("epoch", 2)]


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """A token corpus of ids 0..4999, and 12 grey PNGs whose row 5 (in step 1 at batch 4) is
    corrupt."""
    root = tmp_path_factory.mktemp("commit")
    np.save(root / "ids.npy", np.arange(5000, dtype=np.int32))
    text = forebay.index.tokens(str(root / "text"), str(root / "ids.npy"))
    images = []
    for i in range(12):
        f = root / f"{i}.png"
        Image.new("RGB", (16, 16), (i, i, i)).save(f)
        images.append(str(f))
    forebay.index.table(
        str(root / "images"),
        {"image": images, "label": list(range(12))},
        file_columns={"image": forebay.index.File()},
    )
    bad = Path(images[5])
    bad.write_bytes(b"!" * bad.stat().st_size)
    return text.dataset.dataset_dir, str(root / "images")


def _tokens(uri: str) -> forebay.Pipeline:
    return forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset(uri),
            global_batch_size=8,
            shuffle=forebay.Shuffle.NONE,
            units=forebay.TokenWindows(64),
        ),
        forebay.Tokens(),
    )


def _images(ds: str) -> forebay.Pipeline:
    return forebay.Pipeline(
        forebay.Plan(forebay.Dataset(ds), global_batch_size=4, shuffle=forebay.Shuffle.NONE),
        forebay.Image(),
    ).transform(forebay.Resize((12, 12)))


def _raise_on_step_1(batch: dict[str, Any]) -> dict[str, Any]:
    # Step 1's first window starts at id 512.
    if batch["tokens"][0, 0] == 8 * 64:
        raise RuntimeError("bad batch")
    return batch


def _fail_on_step_1(pipe: forebay.Pipeline, mode: str, match: str) -> forebay.ResumeState:
    """Take step 0, check the checkpoint names step 1, fail on step 1; the state saved after the
    failure."""
    it = pipe.steps() if mode == "steps" else pipe.epoch(0)
    try:
        assert next(it)[0] == 0
        assert pipe.state_dict()["step"] == 1
        with pytest.raises(RuntimeError, match=match):
            next(it)
    finally:
        it.close()
    return pipe.state_dict()


def _first(
    pipe: forebay.Pipeline, state: forebay.ResumeState | None = None
) -> tuple[int, dict[str, Any]]:
    if state is not None:
        pipe.load_state_dict(state)
    it = pipe.steps()
    try:
        if state is None:
            next(it)
        step, b = next(it)
    finally:
        it.close()
    return step, b


def _check_resume(
    fresh: forebay.Pipeline, straight: forebay.Pipeline, state: forebay.ResumeState
) -> None:
    step, b = _first(fresh, state)
    want_step, want = _first(straight)
    assert step == want_step == 1
    for k in ("position", "draw", "row"):
        np.testing.assert_array_equal(np.asarray(b[k]), np.asarray(want[k]), err_msg=k)


@pytest.mark.parametrize(("mode", "prefetch"), MODES)
def test_a_map_that_raises_leaves_the_checkpoint_at_its_step(
    data: tuple[str, str], mode: str, prefetch: int
) -> None:
    uri, _ = data
    tuning = forebay.Tuning(loader=Loader(prefetch=prefetch))
    pipe = _tokens(uri).map(_raise_on_step_1).to_numpy(tuning=tuning)
    state = _fail_on_step_1(pipe, mode, "bad batch")
    assert state["step"] == 1
    assert pipe.stats()["steps"] == 1 and pipe.stats()["samples"] == 8
    _check_resume(_tokens(uri).to_numpy(), _tokens(uri).to_numpy(), state)


@pytest.mark.parametrize(("mode", "prefetch"), MODES)
def test_an_exceeded_failure_limit_leaves_the_checkpoint_at_its_step(
    data: tuple[str, str], mode: str, prefetch: int
) -> None:
    _, ds = data
    tuning = forebay.Tuning(loader=Loader(prefetch=prefetch))
    pipe = _images(ds).to_numpy(tuning=tuning, max_failures=0)
    state = _fail_on_step_1(pipe, mode, "max_failures=0")
    assert state["step"] == 1 and state["position"] == 4
    stats = pipe.stats()
    assert stats["steps"] == 1 and stats["samples"] == 4
    # The refused batch's failure is still reported.
    assert pipe._state["stats"]["failures"] == 1
    _check_resume(_images(ds).to_numpy(), _images(ds).to_numpy(), state)


def test_the_failure_limit_counts_the_batch_it_checks(data: tuple[str, str]) -> None:
    """max_failures=1 allows the one corrupt sample: its batch is delivered and counted with its
    samples."""
    _, ds = data
    pipe = _images(ds).to_numpy(max_failures=1)
    got = [s for s, _ in pipe.epoch(0)]
    assert got == [0, 1, 2] and pipe.stats()["steps"] == 3 and pipe.stats()["samples"] == 12
    assert pipe.state_dict()["step"] == 3
