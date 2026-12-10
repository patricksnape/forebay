"""Pipeline.positions_of(), item_at() and batch_at(): where a row will be delivered (absolute positions), and the
sample and batch there, before training reaches them: the same samples and random draws as the run."""
import numpy as np
import pytest
from PIL import Image

import forebay


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    d = tmp_path_factory.mktemp("positions")
    paths = []
    for i in range(40):
        p = d / f"{i}.png"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (24, 28, 3), np.uint8)).save(p)
        paths.append(str(p))
    forebay.index.table(str(d / "ds"), {"image": paths, "label": [i % 4 for i in range(40)],
                                        "w": [float(i % 4) for i in range(40)]},
                        files={"image": forebay.index.File()})
    return str(d / "ds")


def _pipe(ds, **plan):
    p = forebay.Plan(forebay.Dataset(ds), batch=8, seed=3, **plan)
    return forebay.Pipeline(p).image().transform(forebay.RandomResizedCrop(16), forebay.HFlip()).to_numpy()


def test_positions_are_where_the_plan_delivers_the_row(ds):
    weights = forebay.Weight("w")  # (rows 0, 4, ...: weight 0, never read; the others 1 to 3 copies)
    for plan in ({}, {"shuffle": forebay.Runs(4)}, {"weights": weights}, {"last": forebay.Last.DROP}):
        pipe = _pipe(ds, **plan)
        a, b = pipe.epoch_bounds(0)
        a2, b2 = pipe.epoch_bounds(2)
        view = pipe.plan_view(steps=b2 - a, start=a).samples
        for row in (0, 17, 39):
            want = sorted(int(p) for p in np.asarray(view["position"])[np.asarray(view["row"]) == row])
            assert pipe.positions_of(row, epochs=3) == want, plan
    assert _pipe(ds, weights=weights).positions_of(0, epochs=3) == []


def test_the_sample_and_batch_are_the_run_s(ds):
    pipe = _pipe(ds)
    ps = pipe.positions_of(17, epochs=3)
    assert len(ps) == 3  # (each row once per epoch)
    run = {}
    for step, b in pipe.iter(start_step=0):
        run[step] = {k: np.asarray(b[k]).copy() for k in ("row", "position", "image")}
        if step >= ps[-1] // 8:
            break
    for p in ps:
        step = p // 8
        b = pipe.batch_at(step)
        assert np.array_equal(np.asarray(b["row"]), run[step]["row"])
        assert np.array_equal(np.asarray(b["image"]), run[step]["image"])  # (the same crops and flips)
        item = pipe.item_at(p)
        assert item["row"] == 17 and item["position"] == p and item["step"] == step
        slot = int(np.flatnonzero(run[step]["position"] == p)[0])
        assert np.array_equal(np.asarray(item["image"]), run[step]["image"][slot])


def test_batch_at_leaves_the_resume_point(ds):
    pipe = _pipe(ds)
    pipe.batch_at(9)
    step, _ = next(iter(pipe))
    assert step == 0


def test_an_unread_row_has_no_positions_and_another_rank_s_position_is_refused(ds):
    assert _pipe(ds).positions_of(10_000) == []
    rank1 = _pipe(ds, rank=(2, 1))
    with pytest.raises(ValueError, match="rank 0 of 2"):
        rank1.item_at(0)
    assert rank1.item_at(4)["position"] == 4


def _uses(pipe, row, epochs):
    """The row's samples by epoch: (epoch, its images) for each use."""
    out = {}
    for p in pipe.positions_of(row, epochs=epochs):
        it = pipe.item_at(p)
        out.setdefault(int(it["epoch"]), []).append((np.asarray(it["image"]), int(it["draw"])))
    return out


def test_draws_per_epoch_make_a_row_s_repeats_exact(ds):
    pipe = _pipe(ds, weights=forebay.Weight("w"), draws=forebay.Draws.PER_EPOCH)
    uses = _uses(pipe, 3, epochs=2)  # (row 3: weight 3, three uses an epoch)
    for e, us in uses.items():
        assert len(us) >= 2
        assert all(np.array_equal(us[0][0], u[0]) and us[0][1] == u[1] for u in us), e  # (exact repeats)
    assert not np.array_equal(uses[0][0][0], uses[1][0][0])  # (a new epoch draws anew)
    other = _uses(pipe, 7, epochs=1)[0][0][0]  # (row 7: another image, other draws)
    assert other.shape == uses[0][0][0].shape and not np.array_equal(other, uses[0][0][0])


def test_draws_per_row_keep_a_row_s_augmentation_in_every_epoch(ds):
    pipe = _pipe(ds, draws=forebay.Draws.PER_ROW)
    uses = _uses(pipe, 5, epochs=3)
    imgs = [us[0][0] for us in uses.values()]
    assert len(imgs) == 3 and all(np.array_equal(imgs[0], x) for x in imgs)


def test_draws_per_use_is_the_default_and_keys_on_the_position(ds):
    pipe = _pipe(ds, weights=forebay.Weight("w"))
    step, b = next(iter(pipe))
    assert np.array_equal(np.asarray(b["draw"]), np.asarray(b["position"]))
    us = _uses(pipe, 3, epochs=1)[0]
    assert len(us) >= 2 and not np.array_equal(us[0][0], us[1][0])  # (repeats augmented afresh)
