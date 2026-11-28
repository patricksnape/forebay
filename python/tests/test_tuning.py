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
    pipe = fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path)), batch=2)).tensor("x", fb.DType.FLOAT32, (4,))
    assert "tuning" not in pipe._spec_kw()
    t = fb.Tuning(local_window=1)
    assert pipe.tuned(t)._spec_kw()["tuning"] == {"local_window": 1}
    assert pipe.to_torch("cpu", tuning=t)._tensor_args()[1]["tuning"] == {"local_window": 1}
    assert "local_staged_mb" in default_grid(pipe)
    remote = fb.Pipeline(fb.Plan(fb.Dataset("s3://b/x"), batch=2)).tensor("x", fb.DType.FLOAT32, (4,))
    assert "remote_staged_mb" in default_grid(remote)
    assert default_grid(remote)["io_limit"] == [16, 32, 64, 128] and "io_limit" not in default_grid(pipe)


def test_loader_knobs_override(tmp_path):
    import forebay as fb

    pipe = fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path)), batch=2)).tensor("x", fb.DType.FLOAT32, (4,))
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
    assert p.to_torch("cpu")._threads is None  # default: this machine's cores
    from forebay.host import cores

    assert p.to_torch("cpu")._worker_threads() == cores()
    assert p.tuned(t).to_torch("cpu", threads=3)._threads == 12  # a tuning's knobs win


def test_to_torch_prefetch_knob():
    import forebay as fb

    p = fb.Pipeline(fb.Plan(fb.Dataset("file:///nonexistent"), batch=4))
    # (auto: no map stages -> 2 ahead on helper threads, so the lanes' uploads leave the training loop's thread)
    assert p.to_torch("cpu")._prefetch is None and p.to_torch("cpu")._prefetch_depth() == 2
    txt = p.text("txt", tokenizer=lambda texts: texts)  # (a Python tokenizer holds the GIL: inline)
    assert txt._prefetch_depth() == 0
    assert p.to_torch("cpu", prefetch=2)._prefetch == 2
    assert p.to_torch("cpu", prefetch=2).to_torch("cpu")._prefetch == 2  # kept unless given


def test_tune_ram_budget_stops_trials():
    """A trial past fb.tune's host-RAM budget stops early, is not a candidate and skips the knob's
    larger values; every measured trial reports the RAM it added."""
    import mmap
    from dataclasses import dataclass, field

    from forebay.tuning import Trial, available_ram_bytes, tune

    assert available_ram_bytes() > 0

    class Lib:
        def synchronize(self):
            pass

        def release_cache(self):
            pass

        def is_array(self, b):
            return False

    @dataclass
    class Plan:
        local_batch: int = 1

    @dataclass
    class FakePipe:
        _tuning: object = None
        _lookahead: int = 4
        plan: Plan = field(default_factory=Plan)
        _lib: Lib = field(default_factory=Lib)

        def __iter__(self):
            hold = []
            mb = 40 if (self._tuning and self._tuning.lookahead and self._tuning.lookahead >= 64) else 0
            for i in range(10_000):
                if mb:
                    # (fresh pages from mmap, touched: they add to RSS even late in a long test run, where
                    # a bytearray can reuse heap memory earlier tests left resident)
                    hold.append(mmap.mmap(-1, mb << 20))
                    hold[-1][::4096] = b"\1" * len(range(0, mb << 20, 4096))
                yield i, {}

    rep = tune(FakePipe(), grid={"lookahead": [8, 64, 128]}, batches=5, warmup=1, repeats=1,
               min_seconds=0.05, ram_budget_gb=0.2)
    assert [t.value for t in rep.trials] == [8, 64]  # (128 skipped after 64 went over)
    assert all(isinstance(t, Trial) for t in rep.trials)
    assert rep.trials[0].rejected is None and rep.trials[0].ram_gb < 0.2
    assert rep.trials[1].rejected.startswith("stopped") and not rep.trials[1].kept
    assert "RAM budget 0.2 GB" in rep.text() and "stopped" in rep.text()
