# Logging

forebay logs to standard error from level `INFO` up. `INFO` is a few lines per run: what a pipeline reads and on which
device, the cache of remote reads, a dataset that was indexed, a resume. Nothing is logged per step or per sample at this
level. Your script can change the level and the destination at any time:

```python
--8<-- "snippets/log_setup.py"
```

The log is written by a thread of its own, so the threads that read and decode do not wait for the file. A message below
the level is not formatted: it costs one comparison.

## Levels

| `forebay.log.Level` | What it logs |
|---|---|
| `ERROR` | what stops the run: the error that ended a loop, a crash in an engine thread |
| `WARNING` | what needs attention while the run goes on: requests to storage fail or are throttled, a step has been waited for 30 s, a cache cannot be opened, a sample failed that will stop the run |
| `INFO` | what happens once in a run, the speed of a running loop every minute, a summary of each epoch, and a count of failed samples |
| `DEBUG` | each failed sample with its reason, each request sent again, each engine's start and stop, and the summary of an epoch shorter than ten seconds |

A problem that repeats is logged at most every ten seconds as a warning or info record, with the number of times it
happened. The records in between are at `DEBUG`.

The level is per process. With several ranks, each rank logs its own pipeline; set `WARNING` on all but the first to see
one copy.

## Speed

A running loop logs its speed every minute, and each epoch of ten seconds or more ends with a summary:

```text
step 1,200: 3,214 samples/s in the last 60 s, 2% of it waiting for data (p50 0.11 ms, p95 1.4 ms)
epoch 0: 5,004 batches, 1,281,024 samples in 402.1 s, the first after 1.2 s; 3,195 samples/s, step p50 79.8 ms, p95 87 ms, 2% waiting for data (p50 0.11 ms, p95 1.5 ms)
```

A step is the time from one batch to the next. The wait is the part of it that the loop spent waiting for the batch: if
its share is near zero, training is not limited by data. Percentiles are to within 5%.
[`forebay.log.set_progress(interval_ms=)`][forebay.log.set_progress] changes the interval, and `None` turns the lines off.
[`pipe.stats()`][forebay.Pipeline.stats] returns the same numbers.

## Where the log goes

[`forebay.log.set_sink`][forebay.log.set_sink] takes one of these:

- `forebay.log.Stderr()`: lines on standard error, the default.
- `forebay.log.File(log_path)`: lines added to a file. Give each rank its own.
- `forebay.log.Logger()`: Python's `logging`, under the logger `"forebay"` and one logger for each part, such as
  `"forebay.io"`.
- a function, called with each [`Record`][forebay.log.Record].
- `None`: nowhere.

With `Logger()`, set forebay's own level to `DEBUG` and choose what to keep with `logging`:

```python
--8<-- "snippets/log_logging.py"
```

## Errors and crashes

`Stderr` and `File` have an error on disk or on the terminal before the call that logged it returns. A `Logger` or a function
needs Python to run, so its last records can be lost in a crash.

[`forebay.log.recent()`][forebay.log.recent] returns the last 512 records of level `INFO` and above, whatever the level and
sink are. Add them to your own error reports.

[`forebay.log.report_crashes()`][forebay.log.report_crashes] writes those records when the process gets a segmentation fault
or an abort. Python's `faulthandler` then adds the Python stack, and a core dump is still made:

```python
--8<-- "snippets/log_crash.py"
```

It is off by default because it sets signal handlers.
