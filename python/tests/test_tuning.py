"""fb.Tuning: units, save / load, unknown keys; the pipeline forwards it to every lane's arguments."""
import pytest

import forebay as fb
from forebay.tuning import default_grid


def test_as_kw_units_and_none():
    t = fb.Tuning(io_threads=4, part_mb=2, local_staged_mb=8, inline_first=True)
    assert t.as_kw() == {"io_threads": 4, "part_size": 2 << 20, "local_staged": 8 << 20, "inline_first": True}
    assert fb.Tuning().as_kw() == {} and str(fb.Tuning()) == "Tuning(defaults)"


def test_save_load(tmp_path):
    t = fb.Tuning(io_threads=6, remote_staged_mb=128, remote_window=16)
    p = t.save(str(tmp_path / "sub" / "t.json"), note="test")
    assert fb.Tuning.load(p) == t
    (tmp_path / "bad.json").write_text('{"tuning": {"io_thread": 3}}')
    with pytest.raises(ValueError, match="unknown tuning keys"):
        fb.Tuning.load(str(tmp_path / "bad.json"))


def test_forwarded_to_lane_args(tmp_path):
    pipe = fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path)), batch=2)).tensor("x", "float32", (4,))
    assert "tuning" not in pipe._spec_kw()
    t = fb.Tuning(local_window=1)
    assert pipe.tuned(t)._spec_kw()["tuning"] == {"local_window": 1}
    assert pipe.to_torch("cpu", tuning=t)._tensor_args()[1]["tuning"] == {"local_window": 1}
    assert "local_staged_mb" in default_grid(pipe)
    remote = fb.Pipeline(fb.Plan(fb.Dataset("s3://b/x"), batch=2)).tensor("x", "float32", (4,))
    assert "remote_staged_mb" in default_grid(remote)


def test_loader_knobs_override():
    import forebay as fb

    pipe = fb.Pipeline(fb.Plan(fb.Dataset("/nonexistent"), batch=2)).tensor("x", "float32", (4,))
    t = fb.Tuning(threads=11, lookahead=3)
    assert t.as_kw() == {}
    p = pipe.to_torch("cpu", threads=6, tuning=t)
    assert (p._threads, p._lookahead) == (11, 3)
    assert pipe.tuned(t)._threads == 11


def test_to_torch_keeps_tuned_knobs():
    """.tuned(t).to_torch(device) keeps t (it used to reset the tuning and threads to defaults)."""
    import forebay as fb

    from forebay.tuning import Tuning

    p = fb.Pipeline(fb.Plan(fb.Dataset("file:///nonexistent"), batch=4))
    t = Tuning(threads=12, lookahead=8)
    q = p.tuned(t).to_torch("cpu")
    assert q._tuning == t and q._threads == 12 and q._lookahead == 8
    assert p.to_torch("cpu", threads=3)._threads == 3  # explicit arguments still apply
    assert p.to_torch("cpu")._threads == 6  # defaults unchanged
    assert p.tuned(t).to_torch("cpu", threads=3)._threads == 12  # a tuning's knobs win


def test_to_torch_prefetch_knob():
    import forebay as fb

    p = fb.Pipeline(fb.Plan(fb.Dataset("file:///nonexistent"), batch=4))
    assert p.to_torch("cpu")._prefetch is None and p.to_torch("cpu")._prefetch_depth() == 0  # (auto: no host stage)
    txt = p.text("txt", tokenizer=lambda texts: texts)  # (a Python tokenizer holds the GIL: inline)
    assert txt._prefetch_depth() == 0
    assert p.to_torch("cpu", prefetch=2)._prefetch == 2
    assert p.to_torch("cpu", prefetch=2).to_torch("cpu")._prefetch == 2  # kept unless given
