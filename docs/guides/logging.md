# Logging

When a run is slow, or stops, the log is the first place to look. Forebay writes a few
lines per run to standard error: what the pipeline reads and on which device, the cache
for remote reads, a dataset that was indexed, a resume. It logs nothing per step or per
sample unless you ask.

You can change the level and the destination at any time.

```python
--8<-- "snippets/log_setup.py"
```

## Choose a level { #levels }

The default level is `INFO`. Each level includes the ones above it.

| `forebay.log.Level` | What it logs |
|---|---|
| `ERROR` | What stops the run: the error that ended a loop, or a crash in an engine thread. |
| `WARNING` | What needs attention while the run continues: storage requests that fail or are throttled, a step that has been waited for 30 s, a cache that cannot be opened, a failed sample that will stop the run. |
| `INFO` | What happens once in a run, the speed of a running loop every minute, a summary of each epoch, and a count of failed samples. |
| `DEBUG` | Each failed sample with its reason, each request sent again, each engine's start and stop, and the summary of an epoch shorter than ten seconds. |

A problem that repeats does not fill the log. Forebay logs it at most every ten seconds as
a warning or info record, with the number of times it happened. The records in between are
at `DEBUG`.

**Does logging slow down training?** A separate thread writes the log, so the threads that
read and decode do not wait for the file. A message below the level is never formatted. It
costs one comparison.

**What about several ranks?** The level belongs to the process, and each rank logs its own
pipeline. To see one copy, set `WARNING` on every rank except the first.

## Read the speed { #speed }

A running loop logs its speed every minute. An epoch of ten seconds or more ends with a
summary.

```text
step 1,200: 3,214 samples/s in the last 60 s, 2% of it waiting for data (p50 0.11 ms, p95 1.4 ms)
epoch 0: 5,004 batches, 1,281,024 samples in 402.1 s, the first after 1.2 s; 3,195 samples/s, step p50 79.8 ms, p95 87 ms, 2% waiting for data (p50 0.11 ms, p95 1.5 ms)
```

Look at the share of time spent waiting for data. If it is near zero, the data does not
limit your training.

A *step* is the time from one batch to the next, and the wait is the part of it the loop
spent waiting for the batch. `p50` is the median. 95% of the values are below `p95`. Both
are accurate to within 5%.

[`forebay.log.set_progress(interval_ms=)`][forebay.log.set_progress] changes the interval,
and `None` turns the lines off. [`pipe.stats()`][forebay.Pipeline.stats] returns the same
numbers to your code.

## Send the log somewhere else { #where-the-log-goes }

Pass one of these to [`forebay.log.set_sink`][forebay.log.set_sink].

| Sink | Where the log goes |
|---|---|
| `forebay.log.Stderr()` | Standard error. This is the default. |
| `forebay.log.File(log_path)` | The end of a file. Give each rank its own. |
| `forebay.log.Logger()` | Python's `logging`, under the logger `"forebay"` and one for each part, such as `"forebay.io"`. |
| A function | Your function, called with each [`Record`][forebay.log.Record]. |
| `None` | Nowhere. |

With `Logger()`, two levels apply, Forebay's and Python's. Set Forebay's to `DEBUG` and
choose what to keep with `logging`.

```python
--8<-- "snippets/log_logging.py"
```

## Errors and crashes

**After an error.** [`forebay.log.recent()`][forebay.log.recent] returns the last 512
records of level `INFO` and above, whatever the level and sink are. Add them to your own
error reports.

**After a crash.** A segmentation fault or an abort ends the process before Python can
report anything. [`forebay.log.report_crashes()`][forebay.log.report_crashes] writes the
recent records when that happens. If you also enable Python's `faulthandler`, as here, it
adds the Python stack. The system can still make a core dump.

```python
--8<-- "snippets/log_crash.py"
```

`report_crashes` works on Linux and macOS. It is off by default because it sets signal
handlers.

**Which sink to use.** `Stderr` and `File` have written an error before the call that
logged it returns. `Logger` and functions need Python to run, so a crash can lose their
last records.
