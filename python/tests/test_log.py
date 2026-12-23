"""forebay.log: levels, sinks, forks, crashes, and how much a loop logs."""

import logging
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import forebay
from forebay import _forebay
from forebay.log import Level, Record


@pytest.fixture(autouse=True)
def _default_log():
    yield
    forebay.log.set_level(Level.INFO)
    forebay.log.set_sink(forebay.log.Stderr())


def emit(level, message, once=False):
    forebay.log._emit(level, "test", message, once)


def kept():
    got: list[Record] = []
    forebay.log.set_sink(got.append)
    return got


def dataset(tmp_path, rows=64):
    table = {"x": np.arange(rows * 4, dtype=np.float32).reshape(rows, 4)}
    return forebay.index.table(str(tmp_path / "ds"), table).dataset


def run(code, *args, **env):
    return subprocess.run(
        [sys.executable, "-c", code, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **env},
    )


def test_the_level_is_info_and_python_sets_it():
    got = kept()
    for level in (Level.INFO, Level.DEBUG, Level.WARNING, Level.ERROR):
        forebay.log.set_level(level)
        for each in Level:
            emit(each, f"{each.value} at {level.value}")
    forebay.log.flush()
    order = [Level.DEBUG, Level.INFO, Level.WARNING, Level.ERROR]
    want = [
        f"{e.value} at {at.value}"
        for at in (Level.INFO, Level.DEBUG, Level.WARNING, Level.ERROR)
        for e in Level
        if order.index(e) >= order.index(at)
    ]
    assert [r.message for r in got] == want
    assert (
        "DEBUG"
        not in run("import forebay; forebay.log._emit(forebay.log.Level.DEBUG, 'test', 'x')").stderr
    )


def test_a_record_says_when_where_and_what():
    got = kept()
    before = time.time_ns()
    emit(Level.WARNING, "hello")
    forebay.log.flush()
    (r,) = got
    # (Windows: Python's clock moves in steps of 16 ms, the record's does not)
    assert before <= r.time_ns <= time.time_ns() + 50_000_000
    assert (r.level, r.target, r.message) == (Level.WARNING, "forebay.test", "hello")


def test_a_file_gets_lines_added(tmp_path):
    path = tmp_path / "a.log"
    path.write_text("before\n")
    forebay.log.set_sink(forebay.log.File(path))
    emit(Level.ERROR, "written before the call returns")
    lines = path.read_text().splitlines()
    assert lines[0] == "before" and "written before the call returns" in lines[1]


def test_logging_gets_records_by_part(caplog):
    forebay.log.set_sink(forebay.log.Logger())
    with caplog.at_level(logging.INFO, logger="forebay"):
        emit(Level.INFO, "100% as is: %s {}")
        forebay.log.flush()
    (r,) = [r for r in caplog.records if r.name == "forebay.test"]
    assert (r.levelno, r.getMessage()) == (logging.INFO, "100% as is: %s {}")


def test_a_failing_function_does_not_stop_the_log(monkeypatch):
    raised = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: raised.append(type(u.exc_value)))
    got = []

    def sink(r):
        got.append(r.message)
        raise KeyError(r.message)

    forebay.log.set_sink(sink)
    emit(Level.INFO, "a")
    emit(Level.INFO, "b")
    forebay.log.flush()
    assert got == ["a", "b"] and raised == [KeyError, KeyError]


def test_a_sink_that_logs_does_not_hang():
    got = []

    def sink(r):
        got.append(r.message)
        if len(got) < 3:
            emit(Level.ERROR, f"from the sink {len(got)}")

    forebay.log.set_sink(sink)
    emit(Level.INFO, "first")
    deadline = time.monotonic() + 10
    while len(got) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert got == ["first", "from the sink 1", "from the sink 2"]


def test_wrong_arguments_say_what_to_pass(tmp_path):
    with pytest.raises(TypeError, match=r"Level\.DEBUG"):
        forebay.log.set_level("debug")
    with pytest.raises(TypeError, match="Stderr"):
        forebay.log.set_sink("a.log")
    with pytest.raises(TypeError, match="Stderr"):
        forebay.log.set_sink(forebay.log.Stderr)
    with pytest.raises(OSError):
        forebay.log.set_sink(forebay.log.File(tmp_path / "missing" / "a.log"))


def test_recent_keeps_info_whatever_the_level():
    forebay.log.set_sink(None)
    forebay.log.set_level(Level.ERROR)
    emit(Level.INFO, "kept anyway")
    assert forebay.log.recent()[-1].message == "kept anyway"


def test_a_loop_is_quiet_at_info_and_detailed_at_debug(tmp_path):
    ds = dataset(tmp_path)
    got = kept()
    plan = forebay.Plan(ds, global_batch_size=4, seed=0)
    pipe = forebay.Pipeline(plan, forebay.Tensor("x")).to_numpy()
    for e in range(3):
        for _ in pipe.epoch(e):
            pass
    forebay.log.flush()
    assert len(got) == 1, got
    assert got[0].message.startswith("x of ")
    assert "4 samples a step, on the CPU" in got[0].message
    forebay.log.set_level(Level.DEBUG)
    for _ in pipe.epoch(3):
        pass
    forebay.log.flush()
    text = "\n".join(r.message for r in got[1:])
    assert "epoch 3: 16 batches, 64 samples" in text and "waiting for data" in text


def test_failed_samples_are_counted_at_info_and_listed_at_debug(tmp_path):
    ds = dataset(tmp_path)

    def bad(row):
        if row["row"] % 4 == 0:
            raise ValueError("no such thing")
        return {"y": np.zeros(3)}

    got = kept()
    forebay.log.set_level(Level.DEBUG)
    plan = forebay.Plan(ds, global_batch_size=4, seed=0)
    pipe = forebay.Pipeline(plan, forebay.Python(bad, on_error=forebay.OnError.REPLACE)).to_numpy()
    for _ in pipe.epoch(0):
        pass
    forebay.log.flush()
    failed = [r for r in got if "no such thing" in r.message]
    assert len(failed) >= 16
    assert sum(r.level is Level.INFO for r in failed) <= 1


def test_an_error_that_ends_the_loop_is_logged(tmp_path):
    got = kept()
    plan = forebay.Plan(dataset(tmp_path), global_batch_size=4, seed=0)

    def boom(batch):
        raise ZeroDivisionError("in map")

    with pytest.raises(ZeroDivisionError):
        next(iter(forebay.Pipeline(plan, forebay.Tensor("x")).to_numpy().map(boom)))
    forebay.log.flush()
    (r,) = [r for r in got if r.level is Level.ERROR]
    assert "ZeroDivisionError: in map" in r.message


CRASH = """
import faulthandler, os, signal, sys, forebay
faulthandler.enable()
if len(sys.argv) > 1: forebay.log.set_sink(forebay.log.File(sys.argv[1]))
forebay.log.set_level(forebay.log.Level.ERROR)
forebay.log.report_crashes()
forebay.log._emit(forebay.log.Level.INFO, "test", "the last thing that happened")
os.kill(os.getpid(), signal.SIGSEGV)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("to_file", [False, True])
def test_a_crash_writes_the_recent_log_and_the_python_stack(tmp_path, to_file):
    path = tmp_path / "a.log"
    r = run(CRASH, *([path] if to_file else []))
    assert r.returncode == -signal.SIGSEGV
    assert "the last thing that happened" in (path.read_text() if to_file else r.stderr)
    assert "Segmentation fault" in r.stderr and "line 8" in r.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_logs(tmp_path):
    code = """
import os, sys, forebay
got = open(sys.argv[1], "a", buffering=1)
forebay.log.set_sink(lambda r: got.write(r.message + "\\n"))
forebay.log._emit(forebay.log.Level.INFO, "test", "parent")
if os.fork() == 0:
    forebay.log._emit(forebay.log.Level.INFO, "test", "child")
    forebay.log.flush()
    os._exit(0)
assert os.wait()[1] == 0
forebay.log._emit(forebay.log.Level.INFO, "test", "parent again")
"""
    path = tmp_path / "out"
    r = run(code, path)
    assert r.returncode == 0, r.stderr
    assert path.read_text().split("\n")[:-1] == ["parent", "child", "parent again"]


def test_the_last_records_are_written_at_exit():
    r = run(
        "import forebay\n"
        "for i in range(200): forebay.log._emit(forebay.log.Level.INFO, 'test', f'n{i}.')"
    )
    assert r.returncode == 0 and all(f"n{i}." in r.stderr for i in range(200))


def test_many_threads_lose_nothing_below_the_bound():
    got = kept()

    def work(k):
        for i in range(200):
            emit(Level.INFO, f"{k}/{i}")

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    forebay.log.flush()
    for k in range(8):
        mine = [r.message for r in got if r.message.startswith(f"{k}/")]
        assert mine == [f"{k}/{i}" for i in range(200)]


def test_a_record_below_the_level_is_free():
    forebay.log.set_level(Level.INFO)
    n = 20_000
    t = time.perf_counter()
    for _ in range(n):
        _forebay.log_enabled("debug")
    assert (time.perf_counter() - t) / n < 20e-6


def test_percentiles_are_within_five_percent():
    from forebay._telemetry import ms

    drawn = np.random.default_rng(0).lognormal(0, 2, 20_000)
    t = _forebay.LoopTimes()
    for x in drawn:
        t.add(x / 1e3, 2 * x / 1e3)
    waits, steps = t.counts()
    for q in (0.5, 0.95, 0.99):
        assert ms(waits, q) == pytest.approx(np.quantile(drawn, q), rel=0.06)
        assert ms(steps, q) == pytest.approx(2 * np.quantile(drawn, q), rel=0.06)
    assert ms(_forebay.LoopTimes().counts()[0], 0.5) == 0.0
    t.add(0.0, -1.0)
    t.add(1e9, float("inf"))
    assert sum(t.counts()[0]) == sum(t.counts()[1]) == 20_002


def test_a_running_loop_logs_its_speed_and_an_epoch_its_summary(tmp_path, monkeypatch):
    pipe = forebay.Pipeline(
        forebay.Plan(dataset(tmp_path), global_batch_size=4, seed=0), forebay.Tensor("x")
    ).to_numpy()
    monkeypatch.setattr(forebay.log, "_SUMMARY_S", 0.1)
    got = kept()
    forebay.log.set_progress(interval_ms=50)
    t = time.perf_counter()
    try:
        for _ in pipe.epoch(0):
            time.sleep(0.02)
    finally:
        forebay.log.set_progress()
    ms = 1e3 * (time.perf_counter() - t)
    forebay.log.flush()
    text = [r.message for r in got if r.level is Level.INFO]
    speed = [m for m in text if m.startswith("step ")]
    assert 3 <= len(speed) <= ms / 50
    assert "samples/s" in speed[0] and "waiting for data" in speed[0]
    assert text[-1].startswith("epoch 0: 16 batches, 64 samples in ")
    s = pipe.stats()
    # (at least half of the 16 steps took the median: a slow machine sleeps longer)
    assert 19 < s["step_ms_p50"] < 1.1 * ms / 8 and s["step_ms_p50"] <= s["step_ms_p95"]
    with pytest.raises(ValueError, match="above 0"):
        forebay.log.set_progress(interval_ms=0)


def test_ingest_volumes_reports_through_the_log(tmp_path, capfd):
    from forebay.tools.ingest_volumes import ingest

    vol = np.zeros((8, 8, 8), np.int16)
    cases = [(vol, vol.astype(np.uint8), f"case{i}") for i in range(2)]

    def lines(out):
        got = kept()
        ingest(str(tmp_path / out), cases, chunk=4)
        forebay.log.flush()
        return [(r.level, r.message) for r in got if r.target == "forebay.ingest"]

    written = (Level.INFO, f"2 volumes written to {tmp_path / 'a'}")
    assert lines("a") == [written]
    forebay.log.set_level(Level.DEBUG)
    forebay.log.set_progress(1e-6)
    try:
        got = lines("b")
    finally:
        forebay.log.set_progress()
    assert [m.split(" ")[0] for v, m in got if v is Level.DEBUG] == ["case0:", "case1:"]
    assert [m.split(" ")[0] for v, m in got if v is Level.INFO] == ["1", "2", "2"]
    assert capfd.readouterr().out == ""
