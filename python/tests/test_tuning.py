"""fb.Tuning: units, save / load, unknown keys; the pipeline forwards it to every lane's
arguments."""

import os
import types
import pytest

import forebay as fb
from forebay.tuning import default_grid


def test_as_kw_units_and_none():
    t = fb.Tuning(
        io=fb.tuning.IO(io_threads=4, part_mb=2, inline_first=True),
        tensor=fb.tuning.Tensor(local_staged_mb=8),
    )
    assert t.as_kw() == {
        "io_threads": 4,
        "part_size": 2 << 20,
        "local_staged": 8 << 20,
        "inline_first": True,
    }
    assert fb.Tuning().as_kw() == {} and str(fb.Tuning()) == "Tuning(defaults)"
    assert fb.Tuning(io=fb.tuning.IO(coalesce_kb=0.5)).as_kw() == {"coalesce_gap": 512}


def test_save_load(tmp_path):
    t = fb.Tuning(
        io=fb.tuning.IO(io_threads=6, coalesce_kb=64),
        tensor=fb.tuning.Tensor(remote_staged_mb=128, remote_window=16),
    )
    p = t.save(str(tmp_path / "sub" / "t.json"), note="test")
    assert fb.Tuning.load(p) == t
    (tmp_path / "bad.json").write_text('{"tuning": {"io_thread": 3}}')
    with pytest.raises(ValueError, match="unknown tuning sections"):
        fb.Tuning.load(str(tmp_path / "bad.json"))
    (tmp_path / "bad2.json").write_text('{"tuning": {"io": {"io_thread": 3}}}')
    with pytest.raises(ValueError, match="unknown keys .'io_thread'. in section 'io'"):
        fb.Tuning.load(str(tmp_path / "bad2.json"))
    nested = fb.Tuning(
        loader=fb.tuning.Loader(threads=4), text={"caption_tokens": fb.tuning.Text(workers=2)}
    )
    assert fb.Tuning.load(nested.save(str(tmp_path / "n.json"))) == nested
    assert nested.set() == {"loader.threads": 4, "text.caption_tokens.workers": 2}
    assert (
        nested.with_knob("text.caption_tokens.workers", 3).get("text.caption_tokens.workers") == 3
    )
    assert str(nested) == "Tuning(loader.threads=4, text.caption_tokens.workers=2)"


def test_forwarded_to_lane_args(tmp_path):
    pipe = fb.Pipeline(
        fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=2),
        fb.Tensor("x", dtype=fb.DType.FLOAT32, shape=(4,)),
    )
    assert "tuning" not in pipe._spec_kw()
    t = fb.Tuning(tensor=fb.tuning.Tensor(local_window=1))
    assert pipe.tuned(t)._spec_kw()["tuning"] == {"local_window": 1}
    assert pipe.to_torch("cpu", tuning=t)._tensor_args()[1]["tuning"] == {"local_window": 1}
    assert "tensor.local_staged_mb" in default_grid(pipe)
    remote = fb.Pipeline(
        fb.Plan(fb.Dataset("s3://b/x"), global_batch_size=2),
        fb.Tensor("x", dtype=fb.DType.FLOAT32, shape=(4,)),
    )
    assert "tensor.remote_staged_mb" in default_grid(remote)
    assert default_grid(remote)["io.io_limit"] == [
        16,
        32,
        64,
        128,
    ] and "io.io_limit" not in default_grid(pipe)
    # (inline_first: bools, which the lanes take as is; local sources only)
    assert default_grid(pipe)["io.inline_first"] == [
        False,
        True,
    ] and "io.inline_first" not in default_grid(remote)
    assert all(type(v) is bool for v in default_grid(pipe)["io.inline_first"])
    assert fb.Tuning().with_knob("io.inline_first", True).as_kw()["inline_first"] is True


def test_loader_knobs_override(tmp_path):
    import forebay as fb

    pipe = fb.Pipeline(
        fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=2),
        fb.Tensor("x", dtype=fb.DType.FLOAT32, shape=(4,)),
    )
    t = fb.Tuning(loader=fb.tuning.Loader(threads=11, lookahead=3))
    assert t.as_kw() == {}
    p = pipe.to_torch("cpu", tuning=t)
    assert (p._threads, p._lookahead) == (11, 3)
    assert pipe.tuned(t)._threads == 11


def test_to_torch_keeps_tuned_knobs(tmp_path):
    """.tuned(t).to_torch(device) keeps t (it used to reset the tuning and threads to defaults)."""
    import forebay as fb

    p = fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=4))
    t = fb.Tuning(loader=fb.tuning.Loader(threads=12, lookahead=8))
    q = p.tuned(t).to_torch("cpu")
    assert q._tuning == t and q._threads == 12 and q._lookahead == 8
    assert p.to_torch("cpu", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=3)))._threads == 3
    # Default: this machine's cores.
    assert p.to_torch("cpu")._threads is None
    from forebay.host import cores

    assert p.to_torch("cpu")._worker_threads() == cores()
    # A new tuning replaces the old one whole: its unset knobs go back to their defaults.
    r = p.tuned(t).to_torch("cpu", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=3)))
    assert (r._threads, r._lookahead) == (3, 4)


def test_to_torch_prefetch_knob(tmp_path):
    import forebay as fb

    p = fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=4))
    # Auto: no map stages -> 2 ahead on helper threads, off the training loop's thread.
    assert p.to_torch("cpu")._prefetch is None and p.to_torch("cpu")._prefetch_depth() == 2
    # A Python tokenizer holds the GIL: inline.
    txt = fb.Pipeline(p.plan, fb.Text("txt", tokenizer=lambda texts: texts))
    assert txt._prefetch_depth() == 0
    assert p.to_torch("cpu", tuning=fb.Tuning(loader=fb.tuning.Loader(prefetch=2)))._prefetch == 2
    assert (
        p.to_torch("cpu", tuning=fb.Tuning(loader=fb.tuning.Loader(prefetch=2)))
        .to_torch("cpu")
        ._prefetch
        == 2
    )
    # forebay's own stages run 2 ahead (native, GIL released); a user .map keeps them inline.
    aug = fb.Pipeline(p.plan, fb.Image()).transform(
        fb.RandomResizedCrop(8), fb.HFlip(), fb.Normalize((0.5,) * 3, (0.2,) * 3)
    )
    assert aug.to_torch("cuda:0")._prefetch_depth() == 2
    assert aug.map(lambda b: b).to_torch("cuda:0")._prefetch_depth() == 0
    assert aug.to_torch("cpu")._prefetch_depth() == 2
    assert aug.map(lambda b: b).to_torch("cpu")._prefetch_depth() == 0


def test_tune_ram_budget_stops_trials():
    """A trial past fb.tune's host-RAM budget stops early, is not a candidate and skips the knob's
    larger values; every measured trial reports the RAM it added."""
    import mmap
    from dataclasses import dataclass, field, replace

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
        local_batch_size: int = 1
        dataset: object = field(default_factory=lambda: types.SimpleNamespace(_root="/data"))

    @dataclass
    class FakePipe:
        # A GPU pipeline: tune does not warn.
        _device: object = 0
        _tuning: object = None
        _lookahead: int = 4
        plan: Plan = field(default_factory=Plan)
        _lib: Lib = field(default_factory=Lib)

        def tuned(self, t):
            return replace(self, _tuning=t)

        def __iter__(self):
            hold = []
            la = self._tuning.loader.lookahead if self._tuning else None
            mb = 40 if la and la >= 64 else 0
            # Random bytes: macOS compresses resident pages, and a page that is almost all zeros
            # barely counts towards its RSS.
            noise = os.urandom(mb << 20)
            for i in range(10_000):
                if mb:
                    # Fresh mmap pages add to RSS even late in a run, where a bytearray could reuse
                    # heap memory that earlier tests left resident.
                    hold.append(mmap.mmap(-1, mb << 20))
                    hold[-1][:] = noise
                yield i, {}

    rep = tune(
        FakePipe(),
        grid={"loader.lookahead": [8, 64, 128]},
        batches=5,
        warmup=1,
        repeats=1,
        min_seconds=0.05,
        ram_budget_gb=0.2,
    )
    # 128 skipped after 64 went over.
    assert [t.value for t in rep.trials] == [8, 64]
    assert all(isinstance(t, Trial) for t in rep.trials)
    assert rep.trials[0].rejected is None and rep.trials[0].ram_gb < 0.2
    assert rep.trials[1].rejected.startswith("stopped") and not rep.trials[1].kept
    assert "RAM budget 0.2 GB" in str(rep) and "stopped" in str(rep)


def test_stage_knobs_come_from_tuning(tmp_path):
    """Python-lane, text-stage and video knobs live in the Tuning; a text stage is named by its
    output."""
    from forebay.python_stage import knobs
    from forebay.text import Text

    p = fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=2))
    py = fb.Pipeline(p.plan, fb.Python(lambda s: s))
    assert knobs(py) == (8, 4, 2)
    assert knobs(
        py.tuned(fb.Tuning(python=fb.tuning.Python(threads=3, lookahead=6, steps_in_flight=1)))
    ) == (3, 6, 1)

    txt = fb.Pipeline(p.plan, fb.Text("caption", tokenizer=lambda texts: texts))
    assert txt._text_outputs() == [fb.keys.tokens_of("caption")] == ["caption_tokens"]
    (stage,) = txt.tuned(
        fb.Tuning(text={fb.keys.tokens_of("caption"): fb.tuning.Text(workers=2)})
    )._maps_tuned()
    assert isinstance(stage, Text) and stage.workers == 2
    # The pipeline's own stage is untouched: the tuned copy runs.
    assert txt._maps[0].workers == 0
    with pytest.raises(ValueError, match=r"no forebay\.Text source tokenizes into \['caption'\]"):
        txt.tuned(fb.Tuning(text={"caption": fb.tuning.Text(workers=2)}))._maps_tuned()
    assert "text.caption_tokens.workers" in default_grid(txt)

    clips = fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=2, units=fb.Clips(frames=4))
    vid = (
        fb.Pipeline(clips, fb.Video(decode=fb.VideoDecode.HYBRID))
        .transform(fb.Resize((224, 224)))
        .to_torch("cuda:0")
    )
    assert vid._video_decode(vid._video)[1] == 3
    tv = vid.tuned(fb.Tuning(video=fb.tuning.Video(sessions=5, cpu_decoders=2)))
    assert tv._video_decode(tv._video)[1:] == (5, 2)


def test_tuning_sections_are_typed():
    with pytest.raises(TypeError, match=r"forebay.Tuning\(loader=\): a forebay.tuning.Loader"):
        fb.Tuning(loader=fb.tuning.IO())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown tuning knob"):
        fb.Tuning().with_knob("threads", 4)


def test_tune_warns_on_a_device_less_pipeline_where_a_gpu_is(monkeypatch):
    """A pipeline without an output device runs the CPU path, whose best settings can slow the GPU
    path down."""
    import warnings
    from dataclasses import dataclass, field

    import sys

    from forebay.tuning import tune

    class Lib:
        def synchronize(self):
            pass

        def release_cache(self):
            pass

        def is_array(self, b):
            return False

    @dataclass
    class Plan:
        local_batch_size: int = 1
        dataset: object = field(default_factory=lambda: types.SimpleNamespace(_root="/data"))

    @dataclass
    class FakePipe:
        _device: object = None
        _tuning: object = None
        plan: Plan = field(default_factory=Plan)
        _lib: Lib = field(default_factory=Lib)

        def tuned(self, t):
            return self

        def __iter__(self):
            for i in range(10_000):
                yield i, {}

    monkeypatch.setattr(sys.modules["forebay.capabilities"], "gpu_available", lambda: True)
    kw = dict(grid={"loader.lookahead": [8]}, batches=3, warmup=1, repeats=1, min_seconds=0.01)
    with pytest.warns(UserWarning, match="no output device"):
        tune(FakePipe(), **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tune(FakePipe(_device=0), **kw)


def _fake_rates(monkeypatch, rates):
    """`tune` over a pipeline whose rate depends on `loader.lookahead` alone; returns the calls.

    The first second of a run is 10% slower than the whole."""
    from forebay import tuning

    calls = []

    def measure(pipe, t, batches, warmup, min_seconds, ram_limit, usage, early_to_beat):
        v = t.loader.lookahead
        r = rates[v].pop(0) if isinstance(rates[v], list) else rates[v]
        early = 0.9 * r
        stopped = early_to_beat is not None and early < early_to_beat
        calls.append((v, stopped))
        usage |= dict(ram_gb=0.0, early=early, stopped=float(stopped))
        return (early if stopped else r), 0.0

    monkeypatch.setattr(tuning, "measure", measure)
    monkeypatch.setattr(tuning, "_cache_notes", lambda pipe, t: [])
    return types.SimpleNamespace(_device=0, _tuning=None, tuned=lambda t: None), calls


def test_tune_stops_values_that_are_not_ahead_and_repeats_the_others(monkeypatch):
    from forebay.tuning import tune

    pipe, calls = _fake_rates(monkeypatch, {None: 100.0, 2: 90.0, 3: 101.0, 4: 120.0, 8: 122.5})
    rep = tune(pipe, grid={"loader.lookahead": [2, 3, 4, 8]})
    whole = [v for v, stopped in calls if not stopped]
    # The start twice, the faster value twice, then the start once more. 8 is 2% faster than 4: it
    # runs twice, and is not kept.
    assert [v for v, stopped in calls if stopped] == [2, 3]
    assert whole == [None, None, 4, 4, None, 8, 8]
    assert rep.tuning.loader.lookahead == 4
    # A stopped trial's rate is not the rate of its slow first second.
    assert [t.rate for t in rep.trials] == pytest.approx([90, 101, 120, 122.5])


def test_tune_compares_again_before_it_keeps_a_value(monkeypatch):
    """The machine sped up after the start was measured: the value is no faster than it."""
    from forebay.tuning import tune

    pipe, _ = _fake_rates(monkeypatch, {None: [100.0, 100.0, 120.0], 4: 120.0})
    rep = tune(pipe, grid={"loader.lookahead": [4]})
    assert rep.tuning.loader.lookahead is None and not rep.trials[0].kept
    assert rep.best == 120.0


def test_a_run_stops_after_its_first_second():
    import time

    from forebay.tuning import measure

    lib = types.SimpleNamespace(
        synchronize=lambda: None, release_cache=lambda: None, is_array=lambda b: False
    )

    class Pipe:
        _lib = lib
        plan = types.SimpleNamespace(local_batch_size=1)

        def __iter__(self):
            for i in range(10_000):
                time.sleep(0.005)
                yield i, {}

    slow: dict = {}
    t = time.perf_counter()
    measure(Pipe(), None, batches=5, warmup=1, usage=slow, early_to_beat=1e6)
    assert slow["stopped"] == 1 and time.perf_counter() - t < 2.5
    ahead: dict = {}
    measure(Pipe(), None, batches=5, warmup=1, min_seconds=1.2, usage=ahead, early_to_beat=1.0)
    assert ahead["stopped"] == 0 and ahead["early"] > 1
