"""What forebay logs, how much of it, and where it goes.

forebay logs to standard error from level info up. A training script can change both:

```python
forebay.log.set_level(forebay.log.Level.DEBUG)
forebay.log.set_sink(forebay.log.File("forebay.log"))
```

The engine queues each record and a thread of its own writes it, so the threads that read and decode
do not wait for the sink. A record below the level costs a comparison."""

from __future__ import annotations

import atexit
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

from forebay import _forebay
from forebay.options import Option


class Level(Option):
    """How much forebay logs: records of this level and the more serious ones."""

    DEBUG = "debug"
    """Everything, down to each failed sample, each request sent again, and each engine's start and
    stop."""
    INFO = "info"
    """What happens once, such as a pipeline's first run or a dataset that was indexed; a running
    loop's speed every minute; and a summary of each epoch of ten seconds or more. Nothing per step
    or per sample."""
    WARNING = "warning"
    """The run goes on, but something needs attention: requests to storage fail, or a step has been
    waited for 30 s. A repeated problem is logged every ten seconds at most, with a count."""
    ERROR = "error"
    """The run stops."""


#: Seconds between a loop's progress lines.
_progress_s = 60.0
#: A loop that ran this many seconds logs its summary at info, a shorter one at debug.
_SUMMARY_S = 10.0

_LOGGING = {
    Level.DEBUG: logging.DEBUG,
    Level.INFO: logging.INFO,
    Level.WARNING: logging.WARNING,
    Level.ERROR: logging.ERROR,
}


@dataclass(frozen=True)
class Record:
    """One log record.

    Attributes:
        time_ns: When it was logged, in nanoseconds since 1970 (as `time.time_ns()`).
        level: Its level.
        target: The part of forebay that logged it, such as `forebay.io` or `forebay.image`.
        thread: The name of the engine thread that logged it, or `""` for one of Python's.
        message: What happened."""

    time_ns: int
    level: Level
    target: str
    thread: str
    message: str


@dataclass(frozen=True)
class Stderr:
    """Lines on standard error: the sink a process starts with."""


@dataclass(frozen=True)
class File:
    """Lines added to the end of a file.

    Args:
        log_path: The file. It is created when it does not exist. Give each rank its own."""

    log_path: str | os.PathLike[str]


@dataclass(frozen=True)
class Logger:
    """Python's `logging`: each record goes to the logger named after its target.

    The records of `forebay.io` go to `logging.getLogger("forebay.io")`, so handlers, formats and
    levels set on `"forebay"` or on one part of it apply. forebay's own level is applied first: set
    it to `Level.DEBUG` to leave the choice to `logging`."""


Sink: TypeAlias = Stderr | File | Logger | Callable[[Record], object]
"""Where records go. A function is called with each `Record`, on forebay's logging thread."""


def set_level(level: Level) -> None:
    """Set how much forebay logs in this process.

    Args:
        level: The least serious level to log. A process starts at `Level.INFO`."""
    _forebay.log_set_level(Level.of(level, "forebay.log.set_level(level)").value)


def set_sink(sink: Sink | None) -> None:
    """Set where forebay's log goes in this process.

    ```python
    forebay.log.set_sink(forebay.log.File(f"forebay-{rank}.log"))
    forebay.log.set_sink(forebay.log.Logger())               # Python's logging
    forebay.log.set_sink(lambda record: print(record.message))
    forebay.log.set_sink(None)                               # nowhere
    ```

    Records logged before go to the sink that was set then. Errors reach `Stderr` and `File` before
    the call that logs them returns. A `Logger` or a function needs Python to run, so records can be
    lost when the process crashes: prefer a `File` to investigate a crash.

    Args:
        sink: The sink, or `None` for no log.

    Raises:
        OSError: The file cannot be opened.
        TypeError: `sink` is none of these."""
    if sink is None:
        _forebay.log_to_nothing()
    elif isinstance(sink, Stderr):
        _forebay.log_to_stderr()
    elif isinstance(sink, File):
        _forebay.log_to_file(sink.log_path)
    elif isinstance(sink, Logger):
        _forebay.log_to_python(_to_logging)
    elif not isinstance(sink, type) and callable(sink):
        _forebay.log_to_python(lambda *fields: sink(_record(*fields)))
    else:
        raise TypeError(
            f"forebay.log.set_sink({sink!r}): pass forebay.log.Stderr(), File(path), Logger(), a "
            "function of one record, or None"
        )


def set_progress(interval_ms: float | None = 60_000) -> None:
    """Set how often a running loop logs its speed.

    The line is at level info: the samples per second since the last one, the share of the time the
    loop waited for data, and the median and 95th percentile of the wait for a batch.
    `forebay.tools.ingest_volumes.ingest` logs how many volumes it has encoded as often.

    Args:
        interval_ms: The time between two lines, in ms (a minute at first), or `None` for none.

    Raises:
        ValueError: `interval_ms` is not above 0."""
    global _progress_s
    if interval_ms is not None and not interval_ms > 0:
        raise ValueError(
            f"forebay.log.set_progress(interval_ms={interval_ms}): pass a time above 0"
        )
    _progress_s = float("inf") if interval_ms is None else interval_ms / 1e3


def report_crashes(enabled: bool = True) -> None:
    """Write the recent log when the process crashes in native code.

    On a segmentation fault or an abort, forebay writes the records of
    [`recent`][forebay.log.recent] to the log file, or to standard error without one. What was set
    for the signal before then runs as usual: a core dump, or Python's `faulthandler`, which adds
    the Python stack:

    ```python
    import faulthandler

    faulthandler.enable()
    forebay.log.report_crashes()
    ```

    It is off until you call this, because it sets signal handlers. Linux and macOS only.

    Args:
        enabled: Whether to write it."""
    _forebay.log_report_crashes(enabled)


def recent() -> list[Record]:
    """Return the last 512 records of level info and above, oldest first.

    They are kept whatever the level and sink, so they can go into an error report after the fact.

    Returns:
        The records."""
    return [_record(*fields) for fields in _forebay.log_recent()]


def flush() -> None:
    """Wait until every record logged so far has reached the sink."""
    _forebay.log_flush()


def _record(time_ns: int, level: str, target: str, thread: str, message: str) -> Record:
    return Record(time_ns, Level(level), target, thread, message)


def _to_logging(time_ns: int, level: str, target: str, thread: str, message: str) -> None:
    logger = logging.getLogger(target)
    n = _LOGGING[Level(level)]
    if not logger.isEnabledFor(n):
        return
    r = logger.makeRecord(target, n, "(forebay)", 0, message, (), None)
    r.created, r.msecs = time_ns / 1e9, time_ns // 1_000_000 % 1000
    r.threadName = thread or "python"
    logger.handle(r)


def _emit(level: Level, part: str, message: str, once: bool = False) -> None:
    """Log from forebay's Python code, as `forebay.<part>`."""
    _forebay.log_message(level.value, f"forebay.{part}", message, once)


atexit.register(_forebay.log_at_exit)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_forebay.log_before_fork,
        after_in_parent=lambda: _forebay.log_after_fork(False),
        after_in_child=lambda: _forebay.log_after_fork(True),
    )
