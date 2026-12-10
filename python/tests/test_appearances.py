"""Pipeline.appearances() and Pipeline.batch(): where a row will be delivered, and its batch there, before training
reaches it: the same rows and the same random draws as the run."""
import numpy as np
import pytest
from PIL import Image

import forebay


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    d = tmp_path_factory.mktemp("appear")
    paths = []
    for i in range(40):
        p = d / f"{i}.png"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (24, 28, 3), np.uint8)).save(p)
        paths.append(str(p))
    forebay.index.table(str(d / "ds"), {"image": paths, "label": [i % 4 for i in range(40)]},
                        files={"image": forebay.index.File()})
    plan = forebay.Plan(forebay.Dataset(str(d / "ds")), batch=8, seed=3)
    return forebay.Pipeline(plan).image().transform(forebay.RandomResizedCrop(16), forebay.HFlip()).to_numpy()


def test_a_row_is_found_and_shown_where_the_run_delivers_it(pipe):
    seen = pipe.appearances(17, epochs=3)
    assert [a.epoch for a in seen] == [0, 1, 2]  # (each row once per epoch)
    run = {}
    for step, b in pipe.iter(start_step=0):
        run[step] = (np.asarray(b["row"]).copy(), np.asarray(b["image"]).copy())
        if step >= seen[-1].step:
            break
    for a in seen:
        b = pipe.batch(a.step)
        rows = np.asarray(b["row"])
        assert rows[a.slot] == 17
        assert np.array_equal(rows, run[a.step][0])
        assert np.array_equal(np.asarray(b["image"]), run[a.step][1])  # (the same crop and flip)
    late = pipe.batch(seen[-1].step)
    assert np.array_equal(np.asarray(late["image"]), np.asarray(pipe.batch(seen[-1].step)["image"]))


def test_batch_leaves_the_resume_point(pipe):
    pipe.batch(9)
    step, _ = next(iter(pipe))
    assert step == 0


def test_an_unread_row_has_no_appearances(pipe):
    assert pipe.appearances(10_000) == []
