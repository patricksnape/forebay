"""Chains that would run but deliver unexpected data or checkpoints are refused, or behave as
written (CPU).

From the API review of 2026-12-08: decoder-side sizing with targets that would not follow, inputs a
lane set would drop, a callback before a fused sizing transform, epoch-loop checkpoints and Arrow
row selections."""

import io
import itertools
import os
import wave

import numpy as np
import pytest

import forebay as fb


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    """16 rows: a 16 x 16 PNG, a 16 x 16 uint8 mask tensor, a short WAV and a label."""
    from PIL import Image

    d = tmp_path_factory.mktemp("review")
    cols: dict[str, list[str]] = {"image": [], "mask": [], "audio": [], "mask_png": []}
    for i in range(16):
        img = np.zeros((16, 16, 3), np.uint8)
        img[i % 16, (3 * i) % 16] = 255
        p = d / f"{i:02d}.png"
        Image.fromarray(img).save(p)
        m = d / f"{i:02d}.mask"
        m.write_bytes(np.full((16, 16), i, np.uint8).tobytes())
        a = d / f"{i:02d}.wav"
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes((np.sin(np.arange(800) * (i + 1) / 10) * 8000).astype(np.int16).tobytes())
        a.write_bytes(buf.getvalue())
        mp = d / f"{i:02d}_mask.png"
        Image.fromarray(((np.indices((16, 16)).sum(0) % 2) * 8).astype(np.uint8)).save(mp)
        cols["mask_png"].append(str(mp))
        cols["image"].append(str(p))
        cols["mask"].append(str(m))
        cols["audio"].append(str(a))
    out = str(d / "ds")
    fb.index.table(
        out, {**cols, "label": list(range(16))}, file_columns={k: fb.index.File() for k in cols}
    )
    return fb.Dataset(out)


def _plan(ds, **kw):
    return fb.Plan(ds, global_batch_size=2, seed=0, **{"shuffle": fb.Shuffle.NONE, **kw})


def test_decoder_sizing_moves_targets_with_the_images(ds):
    p = fb.Pipeline(
        _plan(ds),
        fb.Image(),
        fb.Tensor(
            "mask", dtype=fb.DType.UINT8, shape=(16, 16), role=fb.Role.MASK, belongs_to="image"
        ),
    )
    _, b = next(p.transform(fb.Resize((8, 8))).to_numpy().steps())
    assert b["image"].shape[-2:] == (8, 8) and b["mask"].shape[-2:] == (8, 8)
    assert np.array_equal(b["mask"], np.broadcast_to(b["row"][:, None, None], b["mask"].shape))


def test_sources_whose_engines_do_not_join_are_refused(ds):
    with pytest.raises(
        ValueError, match="image 'image' \\+ python.* the rows engine has no join adapter"
    ):
        fb.Pipeline(_plan(ds), fb.Image(), fb.Python(lambda row: row))


def test_a_callback_cannot_precede_decoder_sizing(ds):
    with pytest.raises(ValueError, match="cannot follow the .* stage"):
        fb.Pipeline(_plan(ds), fb.Image()).map(lambda b: b).transform(fb.Resize((8, 8)))


def test_an_epoch_loop_checkpoints_and_resumes_without_repeats(ds):
    def pipe():
        return fb.Pipeline(_plan(ds, shuffle=fb.Shuffle.GLOBAL), fb.Image()).to_numpy()

    p = pipe()
    seen, it = [], p.epoch(0)
    for k, (step, b) in enumerate(it):
        seen.append(b["row"].tolist())
        if k == 1:
            break
    it.close()
    state = p.state_dict()
    # The epoch loop's progress, not the pipeline's own cursor.
    assert state["step"] == 2
    q = pipe()
    q.load_state_dict(state)
    rest = [b["row"].tolist() for _, b in q.epoch(0)]
    full = [b["row"].tolist() for _, b in pipe().epoch(0)]
    # Resumed at step 2: nothing repeated, nothing skipped.
    assert seen + rest == full


def test_row_selections_checkpoint_by_membership(ds):
    pa = pytest.importorskip("pyarrow")
    tables = [pa.table({"_row": [2, 3, 4, 5]}), np.array([5, 4, 3, 2]), [2, 3, 3, 4, 5]]
    states = []
    for rows in tables:
        p = fb.Pipeline(_plan(ds, rows=rows), fb.Image()).to_numpy()
        next(p.steps())
        states.append(p.state_dict())
    # Arrow, NumPy and a list of the same rows: one fingerprint.
    assert len({s["plan"] for s in states}) == 1
    other = fb.Pipeline(_plan(ds, rows=[2, 3, 4, 6]), fb.Image()).to_numpy()
    with pytest.raises(ValueError):
        other.load_state_dict(states[0])


def test_batch_schema_describes_the_next_batch_and_changes_nothing(ds):
    p = fb.Pipeline(
        _plan(ds),
        fb.Image(),
        fb.Tensor("mask", dtype=fb.DType.UINT8, shape=(16, 16)),
        fb.Fields("label"),
    ).to_numpy()
    s = p.batch_schema()
    assert s.step == 0 and {
        "image",
        "mask",
        "label",
        "row",
        "position",
        "epoch",
        "failures",
    } <= set(s)
    assert s["image"] == fb.schema.BatchField("array", "ndarray", "uint8", (2, 3, 16, 16), "cpu")
    assert s["mask"].shape == (2, 16, 16) and s["failures"].kind == "count"
    assert "image" in str(s) and "uint8" in str(s)
    # The pipeline's position is unchanged.
    assert p.state_dict()["step"] == 0 and next(p.steps())[0] == 0


def test_a_mask_image_column_is_resized_by_nearest_neighbour(ds):
    # A mask read as an image column: a photo's filter would blend its labels (0 and 8 into 4).
    p = fb.Pipeline(
        _plan(ds), fb.Image(), fb.Image("mask_png", role=fb.Role.MASK, belongs_to="image")
    ).transform(fb.Resize((8, 8)))
    _, b = next(p.to_numpy().steps())
    assert set(np.unique(b["mask_png"])) <= {0, 8}


def test_a_mask_declared_on_its_source_follows_decoder_sizing(tmp_path):
    from PIL import Image

    paths, masks = [], []
    for i in range(4):
        Image.fromarray(np.full((16, 16, 3), i * 40, np.uint8)).save(tmp_path / f"{i}.png")
        (tmp_path / f"{i}.mask").write_bytes(np.full((16, 16), i, np.uint8).tobytes())
        paths.append(str(tmp_path / f"{i}.png"))
        masks.append(str(tmp_path / f"{i}.mask"))
    root = str(tmp_path / "ds")
    fb.index.table(
        root,
        {"image": paths, "mask": masks},
        file_columns={"image": fb.index.File(), "mask": fb.index.File()},
    )
    # The mask's source says MASK: read as a raw tensor, it follows the decoder-side resize.
    p = fb.Pipeline(
        fb.Plan(fb.Dataset(root), global_batch_size=2, seed=0),
        fb.Image(),
        fb.Tensor(
            "mask", dtype=fb.DType.UINT8, shape=(16, 16), role=fb.Role.MASK, belongs_to="image"
        ),
    ).transform(fb.Resize((8, 8)))
    _, b = next(p.to_numpy().steps())
    assert b["image"].shape[-2:] == (8, 8) and b["mask"].shape[-2:] == (8, 8)
    assert np.array_equal(b["mask"], np.broadcast_to(b["row"][:, None, None], b["mask"].shape))


def test_restoring_at_an_epoch_start_keeps_the_stream_position(tmp_path):
    from PIL import Image

    paths = []
    for i in range(8):
        Image.fromarray(np.full((8, 8, 3), i * 20, np.uint8)).save(tmp_path / f"{i}.png")
        paths.append(str(tmp_path / f"{i}.png"))
    root = str(tmp_path / "ds")
    fb.index.table(
        root, {"image": paths, "label": list(range(8))}, file_columns={"image": fb.index.File()}
    )
    import os

    # An unreadable item: the stream skips it, so positions run ahead of step x batch.
    os.remove(paths[5])

    def pipe():
        return fb.Pipeline(
            fb.Plan(fb.Dataset(root), global_batch_size=2, seed=0, shuffle=fb.Shuffle.NONE),
            fb.Image(),
        ).to_numpy()

    p = pipe()
    full = [(s, b["row"].tolist()) for s, b in itertools.islice(p.steps(), 6)]
    a, _ = p.plan.epoch_bounds(1)
    q = pipe()
    for s, _ in itertools.islice(q.steps(), a):
        pass
    state = q.state_dict()
    assert state["step"] == a
    r = pipe()
    r.load_state_dict(state)
    resumed = [(s, b["row"].tolist()) for s, b in itertools.islice(r.epoch(1), 2)]
    assert resumed == full[a : a + 2]


def test_a_derived_pipeline_keeps_the_loaded_resume_point(ds):
    def pipe():
        return fb.Pipeline(_plan(ds), fb.Image())

    p = pipe().to_numpy()
    it = p.epoch(0)
    for k, _ in enumerate(it):
        if k == 1:
            break
    it.close()
    state = p.state_dict()
    q = pipe()
    q.load_state_dict(state)
    assert next(iter(q.to_numpy().epoch(0)))[0] == 2
    assert next(iter(q.tuned(fb.Tuning()).to_numpy().epoch(0)))[0] == 2


def test_standalone_audio_delivers_fields(ds):
    b = next(fb.Pipeline(_plan(ds), fb.Audio(), fb.Fields("label")).to_numpy().steps())[1]
    assert "audio" in b and b["label"].tolist() == b["row"].tolist()


def test_batch_schema_reports_host_tensors_on_the_cpu(ds):
    s = fb.Pipeline(_plan(ds), fb.Image()).to_dlpack(None).batch_schema()
    assert s["image"].type == "HostTensor" and s["image"].device == "cpu"


def test_consecutive_epochs_carry_the_stream_position(tmp_path):
    from PIL import Image

    paths = []
    for i in range(8):
        Image.fromarray(np.full((8, 8, 3), i * 20, np.uint8)).save(tmp_path / f"{i}.png")
        paths.append(str(tmp_path / f"{i}.png"))
    root = str(tmp_path / "ds")
    fb.index.table(
        root, {"image": paths, "label": list(range(8))}, file_columns={"image": fb.index.File()}
    )
    import os

    # A skip shifts every later position by one.
    os.remove(paths[2])

    def pipe():
        return fb.Pipeline(
            fb.Plan(fb.Dataset(root), global_batch_size=2, seed=0, shuffle=fb.Shuffle.NONE),
            fb.Image(),
        ).to_numpy()

    p = pipe()
    a, b = p.plan.epoch_bounds(1)
    continuous = [b_["row"].tolist() for _, b_ in itertools.islice(p.steps(), b)][a:]
    q = pipe()
    for _ in q.epoch(0):
        pass
    state = q.state_dict()
    consecutive = [b_["row"].tolist() for _, b_ in q.epoch(1)]
    r = pipe()
    r.load_state_dict(state)
    restored = [b_["row"].tolist() for _, b_ in r.epoch(1)]
    assert consecutive == continuous == restored, (consecutive, continuous, restored)


def test_a_checkpoint_needs_the_attributes_it_sampled_by(tmp_path):
    import shutil

    from PIL import Image

    paths = []
    for i in range(32):
        Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(tmp_path / f"{i}.png")
        paths.append(str(tmp_path / f"{i}.png"))

    def dataset(name, labels):
        root = str(tmp_path / name)
        fb.index.table(
            root, {"image": paths, "label": labels}, file_columns={"image": fb.index.File()}
        )
        return fb.Dataset(root)

    def pipe(ds):
        return fb.Pipeline(
            fb.Plan(ds, global_batch_size=4, seed=0, where="label == 1"), fb.Image()
        ).to_numpy()

    a = dataset("a", [i % 2 for i in range(32)])
    # The same rows and keys, the labels inverted.
    b = dataset("b", [1 - i % 2 for i in range(32)])
    p = pipe(a)
    next(p.steps())
    state = p.state_dict()
    with pytest.raises(ValueError, match="sampled_by"):
        pipe(b).load_state_dict(state)
    # A moved copy samples the same rows: it resumes.
    shutil.copytree(tmp_path / "a", tmp_path / "moved")
    q = pipe(fb.Dataset(str(tmp_path / "moved")))
    q.load_state_dict(state)
    assert next(q.steps())[0] == 1


def test_the_plan_view_reads_every_lane(tmp_path):
    from PIL import Image

    paths, extra = [], []
    for i in range(4):
        Image.fromarray(np.full((8, 8, 3), i * 50, np.uint8)).save(tmp_path / f"{i}.png")
        (tmp_path / f"{i}.t").write_bytes(bytes([i]))
        paths.append(str(tmp_path / f"{i}.png"))
        extra.append(str(tmp_path / f"{i}.t"))
    root = str(tmp_path / "ds")
    fb.index.table(
        root,
        {"image": paths, "t": extra},
        file_columns={"image": fb.index.File(), "t": fb.index.File()},
    )
    plan = fb.Plan(fb.Dataset(root), global_batch_size=4, seed=0, shuffle=fb.Shuffle.NONE)
    images = plan.view(steps=1)
    # (the pipeline's own view: the plan's view reads the column its units address alone)
    both = fb.Pipeline(plan, fb.Image(), fb.Tensor("t", dtype=fb.DType.UINT8, shape=(1,))).view(
        steps=1
    )
    png = int(images.samples["bytes"].sum())
    assert (
        int(both.samples["bytes_image"].sum()) == png
        and int(both.samples["bytes_tensors"].sum()) == 4
    )
    assert int(both.samples["bytes"].sum()) == png + 4
    assert int(both.steps["gets"][0]) == int(both.steps["gets_image"][0]) + int(
        both.steps["gets_tensors"][0]
    )


def test_the_prime_order_is_the_global_plans_on_every_rank(ds):
    from forebay.priming import _plan_order

    def order(world_size, rank):
        plan = fb.Plan(ds, global_batch_size=4, seed=0, world_size=world_size, rank=rank)
        return _plan_order(fb.Pipeline(plan, fb.Image()), 16).tolist()

    one = order(1, 0)
    assert sorted(one) == list(range(16))
    assert order(2, 0) == one and order(2, 1) == one and order(4, 3) == one


def test_diversity_is_measured_against_the_plans_label_distribution(tmp_path):
    from PIL import Image

    from forebay._diversity import diversity

    paths = []
    for i in range(64):
        Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(tmp_path / f"{i}.png")
        paths.append(str(tmp_path / f"{i}.png"))
    root = str(tmp_path / "ds")
    fb.index.table(
        root,
        {"image": paths, "label": [i // 16 for i in range(64)]},
        file_columns={"image": fb.index.File()},
    )
    pipe = fb.Pipeline(
        fb.Plan(fb.Dataset(root), global_batch_size=4, seed=0, shuffle=fb.Shuffle.NONE), fb.Image()
    )
    # Storage order: classes 0 and 1 only.
    view = pipe.plan.view(steps=8)
    window = diversity(view)
    planned = diversity(view, pipe._label_distribution())
    assert window["baseline"] == "window" and window["missing_labels"] is None
    assert planned["baseline"] == "plan" and planned["missing_labels"] == 2
    assert planned["diversity"] < window["diversity"] and planned["diversity"] < 0.8


def test_the_row_key_digest_is_recorded_when_the_manifest_is_written(ds):
    from forebay.annotations import _fingerprint
    from forebay import _manifest as M

    meta = M.read_meta(M.manifest_path(ds.dataset_dir + "/_forebay"))
    keys = fb.row_keys(ds)
    assert meta["row_keys"] == f"{len(keys)} rows, keys {_fingerprint(keys)}"


def test_a_plans_identity_is_the_recorded_digest(ds, monkeypatch):
    from forebay import _resume
    from forebay import _manifest as M

    def hashed(*_a, **_k):
        raise AssertionError("every row's key was hashed")

    monkeypatch.setattr(fb, "row_keys", hashed)
    meta = M.read_meta(M.manifest_path(ds.dataset_dir + "/_forebay"))
    assert _resume._dataset_identity(_plan(ds)) == meta["row_keys"]


def test_a_dataset_without_keys_is_identified_by_its_data(tmp_path):
    from forebay import _resume

    ids = []
    for i in range(2):
        root = str(tmp_path / str(i))
        with fb.writer.Writer(
            root, {"value": np.int64, "x": fb.writer.Tensor(np.float32, (2,))}
        ) as w:
            w.write({"value": np.arange(i, i + 4), "x": np.full((4, 2), i, np.float32)})
        ids.append(_resume._dataset_identity(_plan(fb.Dataset(root))))
    assert all(i.startswith("data:") for i in ids) and ids[0] != ids[1]


def test_a_window_pool_is_capped_at_the_datasets_size(ds):
    p = fb.Pipeline(_plan(ds, shuffle=fb.StorageWindow(pool_mb=1024, block_mb=1)), fb.Image())
    assert 0 < p._data_bytes() < 1 << 20
    assert p._spec_kw()["window_pool_mb"] == 2


@pytest.mark.parametrize("kind", ["image", "audio"])
def test_reads_that_all_fail_raise_their_own_error(tmp_path, kind):
    from PIL import Image

    buf = io.BytesIO()
    if kind == "image":
        Image.new("RGB", (16, 16)).save(buf, "PNG")
    else:
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(np.zeros(800, np.int16).tobytes())
    paths = [str(tmp_path / f"{i}.{kind}") for i in range(16)]
    for p in paths:
        with open(p, "wb") as f:
            f.write(buf.getvalue())
    out = str(tmp_path / "ds")
    fb.index.table(out, {kind: paths}, file_columns={kind: fb.index.File()})
    for p in paths:
        os.unlink(p)
    plan = _plan(fb.Dataset(out))
    pipe = (
        fb.Pipeline(plan, fb.Image()).transform(fb.Resize((16, 16)))
        if kind == "image"
        else fb.Pipeline(plan, fb.Audio(rate=8000))
    )
    with pytest.raises(RuntimeError, match="fail|No such file") as e:
        next(pipe.to_numpy().steps())
    assert "engine stopped" not in str(e.value)


def test_the_planners_first_use_order_matches_the_plan_view(ds):
    from forebay.priming import _plan_order

    for shuffle in (fb.Shuffle.GLOBAL, fb.Shuffle.NONE, fb.Runs(4)):
        plan = fb.Plan(ds, global_batch_size=4, seed=1, shuffle=shuffle)
        for p in (
            fb.Pipeline(plan, fb.Image()),
            fb.Pipeline(plan, fb.Image(), fb.Tensor("mask", dtype=fb.DType.UINT8, shape=(16, 16))),
        ):
            a, b = p.plan.epoch_bounds(0)
            rows = p.plan.view(steps=b - a, start=a).samples["row"].tolist()
            want = list(dict.fromkeys(rows)) + [r for r in range(16) if r not in set(rows)]
            assert _plan_order(p, 16).tolist() == want, shuffle


@pytest.fixture(scope="module")
def sorted_ds(tmp_path_factory):
    """64 rows stored by class (4 classes of 16) with a camera attribute that cycles every row (4
    cameras)."""
    from PIL import Image

    d = tmp_path_factory.mktemp("sorted")
    paths = []
    for i in range(64):
        Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(d / f"{i}.png")
        paths.append(str(d / f"{i}.png"))
    root = str(d / "ds")
    fb.index.table(
        root,
        {
            "image": paths,
            "label": [i // 16 for i in range(64)],
            "camera": [i % 4 for i in range(64)],
        },
        file_columns={"image": fb.index.File()},
    )
    return fb.Dataset(root)


def test_diversity_across_windows_epochs_and_attributes(sorted_ds):
    from forebay._diversity import diversity_across

    stored = fb.Pipeline(
        fb.Plan(sorted_ds, global_batch_size=8, seed=0, shuffle=fb.Shuffle.NONE), fb.Image()
    )
    a = diversity_across(stored, windows=4, steps=2, epochs=2)
    # +1 across the boundary.
    assert a["by"] == "label" and a["baseline"] == "plan" and len(a["windows"]) == 5
    # 2 steps of one class.
    assert {w["epoch"] for w in a["windows"]} == {0, 1} and a["missing_max"] == 3
    assert a["diversity_min"] < 0.4
    # Storage order cycles cameras every row: by camera, the same plan mixes as well as i.i.d.
    cam = diversity_across(stored, windows=4, steps=2, epochs=2, by="camera")
    assert cam["by"] == "camera" and cam["missing_max"] == 0 and cam["diversity_min"] > 0.9
    shuffled = fb.Pipeline(fb.Plan(sorted_ds, global_batch_size=8, seed=0), fb.Image())
    assert (
        diversity_across(shuffled, windows=4, steps=2, epochs=2)["diversity_min"]
        > a["diversity_min"]
    )
    # A window longer than an epoch sees each row again an epoch of steps later.
    long = diversity_across(stored, windows=1, steps=12, epochs=1)
    assert long["repeat_steps_min"] == 8
    with pytest.raises(ValueError, match="no such attribute"):
        diversity_across(stored, by="scene")


def test_the_summary_names_labels_the_viewed_steps_miss(sorted_ds):
    view = fb.Plan(sorted_ds, global_batch_size=8, seed=0, shuffle=fb.Shuffle.NONE).view(steps=2)
    assert view.summary()["labels_missing"] == 3
