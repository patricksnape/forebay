"""Pipeline.positions_of(), item_at() and batch_at(): where a row will be delivered (absolute
positions), and the sample and batch there, before training reaches them: the same samples and
random draws as the run."""

from pathlib import Path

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
    forebay.index.table(
        str(d / "ds"),
        {
            "image": paths,
            "label": [i % 4 for i in range(40)],
            "w": [float(i % 4) for i in range(40)],
        },
        file_columns={"image": forebay.index.File()},
    )
    return str(d / "ds")


def _pipe(ds, **plan):
    p = forebay.Plan(forebay.Dataset(ds), global_batch_size=8, seed=3, **plan)
    return (
        forebay.Pipeline(p, forebay.Image())
        .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
        .to_numpy()
    )


def test_positions_are_where_the_plan_delivers_the_row(ds):
    # Rows 0, 4, ...: weight 0, never read; the others 1 to 3 copies.
    weights = forebay.Weight("w")
    for plan in (
        {},
        {"shuffle": forebay.Runs(4)},
        {"weights": weights},
        {"last": forebay.Last.DROP},
    ):
        pipe = _pipe(ds, **plan)
        a, b = pipe.plan.epoch_bounds(0)
        a2, b2 = pipe.plan.epoch_bounds(2)
        view = pipe.plan.view(steps=b2 - a, start=a).samples
        for row in (0, 17, 39):
            want = sorted(
                int(p) for p in np.asarray(view["position"])[np.asarray(view["row"]) == row]
            )
            assert pipe.positions_of(row, epochs=range(3)) == want, plan
    assert _pipe(ds, weights=weights).positions_of(0, epochs=range(3)) == []


def test_the_sample_and_batch_are_the_run_s(ds):
    pipe = _pipe(ds)
    ps = pipe.positions_of(17, epochs=range(3))
    # Each row once per epoch.
    assert len(ps) == 3
    run = {}
    for step, b in pipe.steps(start_step=0):
        run[step] = {k: np.asarray(b[k]).copy() for k in ("row", "position", "image")}
        if step >= ps[-1] // 8:
            break
    for p in ps:
        step = p // 8
        b = pipe.batch_at(step)
        assert np.array_equal(np.asarray(b["row"]), run[step]["row"])
        # The same crops and flips.
        assert np.array_equal(np.asarray(b["image"]), run[step]["image"])
        item = pipe.item_at(p)
        assert item["row"] == 17 and item["position"] == p and item["step"] == step
        slot = int(np.flatnonzero(run[step]["position"] == p)[0])
        assert np.array_equal(np.asarray(item["image"]), run[step]["image"][slot])


def test_batch_at_leaves_the_resume_point(ds):
    pipe = _pipe(ds)
    pipe.batch_at(9)
    step, _ = next(pipe.steps())
    assert step == 0


def test_an_unread_row_has_no_positions_and_another_rank_s_position_is_refused(ds):
    assert _pipe(ds).positions_of(10_000) == []
    rank1 = _pipe(ds, world_size=2, rank=1)
    with pytest.raises(ValueError, match="rank 0 of 2"):
        rank1.item_at(0)
    assert rank1.item_at(4)["position"] == 4


def _uses(pipe, row, epochs):
    """The row's samples by epoch: (epoch, its images) for each use."""
    out = {}
    for p in pipe.positions_of(row, epochs=range(epochs)):
        it = pipe.item_at(p)
        out.setdefault(int(it["epoch"]), []).append((np.asarray(it["image"]), int(it["draw"])))
    return out


def test_draws_per_epoch_make_a_row_s_repeats_exact(ds):
    pipe = _pipe(ds, weights=forebay.Weight("w"), draws=forebay.Draws.PER_EPOCH)
    # Row 3: weight 3, three uses an epoch.
    uses = _uses(pipe, 3, epochs=2)
    for e, us in uses.items():
        assert len(us) >= 2
        # Exact repeats.
        assert all(np.array_equal(us[0][0], u[0]) and us[0][1] == u[1] for u in us), e
    # A new epoch draws anew.
    assert not np.array_equal(uses[0][0][0], uses[1][0][0])
    # Row 7: another image, other draws.
    other = _uses(pipe, 7, epochs=1)[0][0][0]
    assert other.shape == uses[0][0][0].shape and not np.array_equal(other, uses[0][0][0])


def test_draws_per_row_keep_a_row_s_augmentation_in_every_epoch(ds):
    pipe = _pipe(ds, draws=forebay.Draws.PER_ROW)
    uses = _uses(pipe, 5, epochs=3)
    imgs = [us[0][0] for us in uses.values()]
    assert len(imgs) == 3 and all(np.array_equal(imgs[0], x) for x in imgs)


def test_draws_per_use_is_the_default_and_keys_on_the_use(ds):
    pipe = _pipe(ds, weights=forebay.Weight("w"))
    step, b = next(pipe.steps())
    draws = np.asarray(b["draw"])
    # One key per use.
    assert draws.dtype == np.int64 and len(set(draws.tolist())) == len(draws)
    # The plan's view of a use gives the key the run delivers.
    for i in range(3):
        assert int(pipe.item_at(int(b["position"][i]))["draw"]) == int(draws[i])
    us = _uses(pipe, 3, epochs=1)[0]
    # Repeats augmented afresh.
    assert len(us) >= 2 and not np.array_equal(us[0][0], us[1][0])


def test_a_failed_read_moves_no_other_sample(tmp_path):
    """Row 0's file is gone: the run replaces it in its slot, and every other sample stays where the
    plan put it, so batch_at and item_at give what the run delivered."""
    import os
    import warnings

    paths = []
    for i in range(7):
        p = tmp_path / f"{i}.jpg"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (24, 28, 3), np.uint8)).save(p)
        paths.append(str(p))
    forebay.index.table(
        str(tmp_path / "ds"),
        {"image": paths, "label": [0] * 7},
        file_columns={"image": forebay.index.File()},
    )
    os.remove(paths[0])
    plan = forebay.Plan(
        forebay.Dataset(str(tmp_path / "ds")),
        global_batch_size=4,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
    )
    pipe = (
        forebay.Pipeline(plan, forebay.Image()).transform(forebay.RandomResizedCrop(16)).to_numpy()
    )
    live = {}
    with pytest.warns(RuntimeWarning, match="failed to read or decode") as warned:
        for step, b in pipe.steps(start_step=0):
            live[step] = {k: np.array(b[k]) for k in ("row", "position", "image")}
            if step == 1:
                break
    # The warning, and the pipeline afterwards, name the file and the reason.
    (failed, again) = pipe.failed_samples()
    assert (failed.step, failed.row, failed.source) == (0, 0, "image")
    assert failed.path is not None and Path(failed.path) == Path(paths[0])
    assert (again.step, again.row) == (1, 0) and failed.stage is forebay.errors.Stage.READ
    message = str(warned[0].message)
    assert Path(paths[0]).as_posix() in message and failed.reason in message
    assert live[0]["row"][1:].tolist() == [1, 2, 3] and live[0]["row"][0] in (1, 2, 3)
    assert live[1]["position"][:3].tolist() == [4, 5, 6]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert pipe.batch_at(1)["row"].tolist() == live[1]["row"].tolist()
        with pytest.raises(ValueError, match="another sample in its place"):
            pipe.item_at(0)
        for slot in range(3):
            item = pipe.item_at(4 + slot)
            assert item["step"] == 1
            np.testing.assert_array_equal(np.asarray(item["image"]), live[1]["image"][slot])


@pytest.fixture(scope="module")
def wavs(tmp_path_factory):
    import wave

    d = tmp_path_factory.mktemp("wavs")
    paths, durs = [], []
    for i in range(12):
        dur = (0.10, 0.15, 0.20, 0.25)[i % 4]
        p = d / f"{i}.wav"
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(
                (np.sin(np.arange(int(8000 * dur)) / 9) * 8000).astype(np.int16).tobytes()
            )
        paths.append(str(p))
        durs.append(dur)
    forebay.index.table(
        str(d / "ds"),
        {"audio": paths, "duration": durs, "label": [0] * 12},
        file_columns={"audio": forebay.index.File()},
    )
    return str(d / "ds")


def test_a_budgeted_audio_epoch_delivers_every_clip_and_positions_are_found(wavs):
    plan = forebay.Plan(
        forebay.Dataset(wavs),
        global_batch_size=4,
        seed=1,
        last=forebay.Last.PARTIAL,
        units=forebay.Spans(max_seconds=0.25),
        batching=forebay.Budget(seconds=0.5, buckets=[0.18, 0.30]),
    )
    pipe = forebay.Pipeline(plan, forebay.Audio(rate=8000)).to_numpy()
    for e in (0, 1):
        batches = list(pipe.epoch(e))
        assert len(batches) == plan.steps(e)
        rows = np.concatenate([np.asarray(b["row"]) for _, b in batches])
        # Every clip once.
        assert sorted(rows.tolist()) == list(range(12)), e
        assert all((np.asarray(b["epoch"]) == e).all() for _, b in batches)
        for _, b in batches[:3]:
            for p in np.asarray(b["position"])[:2]:
                assert pipe.item_at(int(p))["position"] == p


@pytest.mark.parametrize(
    "budget",
    [
        {"seconds": 0},
        {"seconds": 1, "quadratic": -1.0},
        {"seconds": 1, "bucket_seconds": (1.0, 0.0)},
    ],
)
def test_a_budget_that_cannot_be_planned_is_refused(wavs, budget):
    """The budget's cost rule is checked by the time the pipeline opens: positive limits and
    quadratic term."""
    with pytest.raises((RuntimeError, ValueError), match="positive"):
        plan = forebay.Plan(
            forebay.Dataset(wavs),
            global_batch_size=4,
            seed=1,
            units=forebay.Spans(max_seconds=0.25),
            batching=forebay.Budget(**budget, buckets=[0.18, 0.30]),
        )
        next(forebay.Pipeline(plan, forebay.Audio(rate=8000)).to_numpy().steps())


def test_a_budgeted_epoch_over_two_ranks_counts_every_clip_once(wavs):
    """Ranks run the same steps; a rank whose share of the last step is past the epoch gets an empty
    batch."""
    rows, steps = [], []
    for rank in (0, 1):
        plan = forebay.Plan(
            forebay.Dataset(wavs),
            global_batch_size=12,
            seed=1,
            world_size=2,
            rank=rank,
            units=forebay.Spans(max_seconds=0.25),
            batching=forebay.Budget(seconds=0.5),
            last=forebay.Last.PARTIAL,
        )
        pipe = forebay.Pipeline(plan, forebay.Audio(rate=8000)).to_numpy()
        batches = list(pipe.epoch(0))
        steps.append(len(batches))
        for _, b in batches:
            assert (np.asarray(b["epoch"]) == 0).all()
            rows += np.asarray(b["row"]).tolist()
            for p in np.asarray(b["position"]).tolist():
                assert pipe.item_at(int(p))["position"] == p
        # The view shows what is delivered: a filler batch's clips (another rank's) are not ours.
        # (the last step first, then all of them: the planner's scan restarts for an earlier step)
        last = len(batches) - 1
        tail = plan.view(steps=1, start=last).samples
        assert tail["row"].tolist() == np.asarray(batches[last][1]["row"]).tolist()
        sm = plan.view(steps=len(batches)).samples
        for s, b in batches:
            assert sm["row"][sm["step"] == s].tolist() == np.asarray(b["row"]).tolist()
    assert steps[0] == steps[1]
    # Every clip exactly once across the ranks.
    assert sorted(rows) == list(range(12))


def test_a_steps_start_is_its_own(tmp_path):
    """steps(start_step=) starts that stream only: a later iteration starts at the resume point."""
    from PIL import Image

    d = tmp_path / "img" / "a"
    d.mkdir(parents=True)
    for i in range(8):
        Image.fromarray(np.full((8, 8, 3), i * 20, np.uint8)).save(d / f"{i}.png")
    forebay.index.files(
        str(tmp_path / "ds"),
        str(tmp_path / "img" / "**" / "*.png"),
        fields_from_path=forebay.index.IMAGE_FOLDER,
    )
    plan = forebay.Plan(
        forebay.Dataset(str(tmp_path / "ds")), global_batch_size=2, shuffle=forebay.Shuffle.NONE
    )
    pipe = forebay.Pipeline(plan, forebay.Image()).to_numpy()
    it = pipe.steps(start_step=3)
    # Closed before its first batch.
    it.close()
    it = pipe.steps()
    assert next(it)[0] == 0
    it.close()
    it = pipe.steps(start_step=2)
    # Its progress is the pipeline's.
    assert next(it)[0] == 2 and pipe.state_dict()["step"] == 3
    it.close()
    with pytest.raises(TypeError, match="range"):
        pipe.positions_of(0, epochs=2)


def test_draw_keys_differ_by_seed(ds):
    """A draw key folds in the plan seed: the same uses under two seeds get different keys."""

    def keys(seed):
        p = forebay.Plan(
            forebay.Dataset(ds), global_batch_size=8, seed=seed, shuffle=forebay.Shuffle.NONE
        )
        b = (
            forebay.Pipeline(p, forebay.Image())
            .transform(forebay.Resize(16), forebay.CenterCrop(16))
            .to_numpy()
            .batch_at(0)
        )
        return np.asarray(b["position"]), np.asarray(b["draw"])

    (p0, d0), (p1, d1) = keys(0), keys(1)
    assert np.array_equal(p0, p1) and not np.any(d0 == d1) and len(set(d0.tolist())) == len(d0)
