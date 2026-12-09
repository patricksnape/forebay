"""Chains that would run but deliver unexpected data or checkpoints are refused, or behave as written (CPU).

From the API review of 2026-12-08: decoder-side sizing with targets that would not follow, inputs a lane set would
drop, a callback before a fused sizing transform, epoch-loop checkpoints and Arrow row selections."""
import io
import itertools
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
    fb.index.table(out, {**cols, "label": list(range(16))}, files={k: fb.index.File() for k in cols})
    return fb.Dataset(out)


def _plan(ds, **kw):
    return fb.Plan(ds, batch=2, seed=0, **{"shuffle": fb.Shuffle.NONE, **kw})


def test_decoder_sizing_refuses_targets_that_would_not_follow(ds):
    p = fb.Pipeline(_plan(ds)).image().tensor("mask", fb.DType.UINT8, (16, 16))
    with pytest.raises(ValueError, match=r"mask \(MASK\) would not stay aligned"):
        p.transform(fb.Resize((8, 8)), targets={"mask": fb.Role.MASK})
    # Without decoder sizing, a geometric op moves the mask with the image.
    _, b = next(iter(p.transform(fb.HFlip(1.0), targets={"mask": fb.Role.MASK}).to_numpy()))
    assert b["image"].shape[-2:] == (16, 16) and b["mask"].shape[-2:] == (16, 16)


def test_inputs_no_lane_set_delivers_together_are_refused(ds):
    p = fb.Pipeline(_plan(ds)).audio().tensor("mask", fb.DType.UINT8, (16, 16))
    with pytest.raises(ValueError, match="audio \\+ tensor|tensor \\+ audio"):
        p.to_numpy()
    with pytest.raises(ValueError, match="no lane set delivers"):
        next(iter(p))


def test_a_callback_cannot_precede_decoder_sizing(ds):
    with pytest.raises(ValueError, match="cannot follow the .* stage"):
        fb.Pipeline(_plan(ds)).image().map(lambda b: b).transform(fb.Resize((8, 8)))


def test_an_epoch_loop_checkpoints_and_resumes_without_repeats(ds):
    def pipe():
        return fb.Pipeline(_plan(ds, shuffle=fb.Shuffle.GLOBAL)).image().to_numpy()

    p = pipe()
    seen, it = [], p.epoch(0)
    for k, (step, b) in enumerate(it):
        seen.append(b["row"].tolist())
        if k == 1:
            break
    it.close()
    state = p.state_dict()
    assert state["step"] == 2  # (the epoch loop's progress, not the pipeline's own cursor)
    q = pipe()
    q.load_state_dict(state)
    rest = [b["row"].tolist() for _, b in q.epoch(0)]
    full = [b["row"].tolist() for _, b in pipe().epoch(0)]
    assert seen + rest == full  # (resumed at step 2: nothing repeated, nothing skipped)


def test_row_selections_checkpoint_by_membership(ds):
    pa = pytest.importorskip("pyarrow")
    tables = [pa.table({"_row": [2, 3, 4, 5]}), np.array([5, 4, 3, 2]), [2, 3, 3, 4, 5]]
    states = []
    for rows in tables:
        p = fb.Pipeline(_plan(ds, rows=rows)).image().to_numpy()
        next(iter(p))
        states.append(p.state_dict())
    assert len({s["plan"] for s in states}) == 1  # (Arrow, NumPy and a list of the same rows: one fingerprint)
    other = fb.Pipeline(_plan(ds, rows=[2, 3, 4, 6])).image().to_numpy()
    with pytest.raises(ValueError):
        other.load_state_dict(states[0])


def test_batch_schema_describes_the_next_batch_and_changes_nothing(ds):
    p = fb.Pipeline(_plan(ds)).image().tensor("mask", fb.DType.UINT8, (16, 16)).to_numpy()
    s = p.batch_schema()
    assert s.step == 0 and {"image", "mask", "label", "row", "position", "epoch", "failures"} <= set(s)
    assert s["image"] == fb.BatchField("array", "ndarray", "uint8", (2, 3, 16, 16), "cpu")
    assert s["mask"].shape == (2, 16, 16) and s["failures"].kind == "count"
    assert "image" in str(s) and "uint8" in str(s)
    assert p.state_dict()["step"] == 0 and next(iter(p))[0] == 0  # (the pipeline's position is unchanged)


def test_a_mask_is_never_resized_by_the_decoder(ds):
    # A mask read as an image column: the decoder would blend its labels (0 and 8 became 4 everywhere).
    p = fb.Pipeline(_plan(ds)).image().image(column="mask_png")
    with pytest.raises(ValueError, match=r"mask_png \(MASK\)"):
        p.transform(fb.Resize((8, 8)), columns=["image", "mask_png"], targets={"mask_png": fb.Role.MASK})


def test_targets_are_checked_on_the_finished_pipeline(tmp_path):
    from PIL import Image

    paths, masks = [], []
    for i in range(4):
        Image.fromarray(np.full((16, 16, 3), i * 40, np.uint8)).save(tmp_path / f"{i}.png")
        (tmp_path / f"{i}.mask").write_bytes(np.full((16, 16), i, np.uint8).tobytes())
        paths.append(str(tmp_path / f"{i}.png"))
        masks.append(str(tmp_path / f"{i}.mask"))
    root = str(tmp_path / "ds")
    fb.index.table(root, {"image": paths, "mask": masks}, files={"image": fb.index.File(), "mask": fb.index.File()})
    fb.set_kinds(root, {"mask": fb.Kind(role=fb.Role.MASK)})
    # The mask is added after the decoder-side resize: the check runs again when the pipeline is built.
    p = (fb.Pipeline(fb.Plan(fb.Dataset(root), batch=2, seed=0)).image().transform(fb.Resize((8, 8)))
         .tensor("mask", fb.DType.UINT8, (16, 16)))
    with pytest.raises(ValueError, match=r"mask \(MASK\)"):
        p.to_numpy()


def test_restoring_at_an_epoch_start_keeps_the_stream_position(tmp_path):
    from PIL import Image

    paths = []
    for i in range(8):
        Image.fromarray(np.full((8, 8, 3), i * 20, np.uint8)).save(tmp_path / f"{i}.png")
        paths.append(str(tmp_path / f"{i}.png"))
    root = str(tmp_path / "ds")
    fb.index.table(root, {"image": paths, "label": list(range(8))}, files={"image": fb.index.File()})
    import os

    os.remove(paths[5])  # (an unreadable item: the stream skips it, so positions run ahead of step x batch)

    def pipe():
        return fb.Pipeline(fb.Plan(fb.Dataset(root), batch=2, seed=0, shuffle=fb.Shuffle.NONE)).image().to_numpy()

    p = pipe()
    full = [(s, b["row"].tolist()) for s, b in itertools.islice(p, 6)]
    a, _ = p.epoch_bounds(1)
    q = pipe()
    for s, _ in itertools.islice(q, a):
        pass
    state = q.state_dict()
    assert state["step"] == a
    r = pipe()
    r.load_state_dict(state)
    resumed = [(s, b["row"].tolist()) for s, b in itertools.islice(r.epoch(1), 2)]
    assert resumed == full[a:a + 2]


def test_a_derived_pipeline_keeps_the_loaded_resume_point(ds):
    def pipe():
        return fb.Pipeline(_plan(ds)).image()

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
    b = next(iter(fb.Pipeline(_plan(ds)).audio().fields("label").to_numpy()))[1]
    assert "audio" in b and b["label"].tolist() == b["row"].tolist()


def test_batch_schema_reports_host_tensors_on_the_cpu(ds):
    s = fb.Pipeline(_plan(ds)).image().to_dlpack(None).batch_schema()
    assert s["image"].type == "HostTensor" and s["image"].device == "cpu"


def test_consecutive_epochs_carry_the_stream_position(tmp_path):
    from PIL import Image

    paths = []
    for i in range(8):
        Image.fromarray(np.full((8, 8, 3), i * 20, np.uint8)).save(tmp_path / f"{i}.png")
        paths.append(str(tmp_path / f"{i}.png"))
    root = str(tmp_path / "ds")
    fb.index.table(root, {"image": paths, "label": list(range(8))}, files={"image": fb.index.File()})
    import os

    os.remove(paths[2])  # (a skip shifts every later position by one)

    def pipe():
        return fb.Pipeline(fb.Plan(fb.Dataset(root), batch=2, seed=0, shuffle=fb.Shuffle.NONE)).image().to_numpy()

    p = pipe()
    a, b = p.epoch_bounds(1)
    continuous = [b_["row"].tolist() for _, b_ in itertools.islice(p, b)][a:]
    q = pipe()
    for _ in q.epoch(0):
        pass
    state = q.state_dict()
    consecutive = [b_["row"].tolist() for _, b_ in q.epoch(1)]
    r = pipe()
    r.load_state_dict(state)
    restored = [b_["row"].tolist() for _, b_ in r.epoch(1)]
    assert consecutive == continuous == restored, (consecutive, continuous, restored)
