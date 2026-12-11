"""What a pipeline will read, as columns: for plots, comparisons and throughput estimates.

    view = pipe.plan_view(steps=500)              # inspect the plan on the CPU
    view.sql("SELECT label, COUNT(*) n FROM samples GROUP BY label ORDER BY n DESC LIMIT 5")
    view.save("plan")                             # Parquet: samples, steps, meta (+ estimate)
    view.samples["label"], view.steps["gets"]     # numpy columns (pandas: view.to_pandas())
    view.summary()                                # distribution + request numbers
    view.estimate(latency_ms=25, bandwidth_gbps=1, concurrency=64, decode_ms_per_sample=0.5)
    pipe.plan_view(shuffle=forebay.Runs(64)).summary()   # compare another plan

Columns by pipeline (view.kind, a forebay.options.Lane):
- IMAGE. samples: step, slot, position, epoch, unit (planned unit), row (first dataset row read),
  rows (rows read: clip frames), label, bytes, copy (window plans: which use of the row this epoch).
  steps: step, merge_group (first step of the merge group its reads go out with), samples, reads,
  bytes, gets, fetched (merged GETs split between the steps they serve, by bytes; window plans: a
  window's block reads at its first step), window, well_formed (the batch satisfies the rule).
- AUDIO. samples: step, slot, position, epoch, row, bucket, duration (manifest, s), seconds
  (delivered: cut to max_seconds or the window), bytes. steps: step, bucket, samples, reads, bytes,
  gets, fetched, batch_seconds (T of the [B, C, T] batch), audio_seconds, padded_seconds, pool_hits
  and decoded_seconds (Tuning(decoded_pool_mb): uses served from the host decoded pool; samples
  pool_hit).
- TENSOR. samples: step, slot, position, epoch, row, label (the dataset's `label` column, -1
  without one), bytes, ok (every tensor has the configured size). steps: step, samples, reads,
  bytes, gets (one per part_size segment of each tensor: the lane streams tensors one by one),
  fetched.
- VIDEO. samples: step, slot, position, epoch, unit, row (video), copy, bucket, lo / hi (the
  unit's span, s), draw (clip draw in [0, 1)), duration / width / height (the video's), and with
  resolve=True: ok (plannable), t0, span (s), frames (shown), decoded (frames the lane decodes:
  exact where decoded_exact, from the clip's media; else scaled by the sampled share),
  decoded_upper (every packet of the clip's GOP groups), gets, bytes, aligned (keyframe start),
  short. steps: step, bucket, samples, decoded, decoded_px, gets,
  bytes, fetched (resolved columns are 0 unless resolve=True).
"""
from __future__ import annotations

import math
import os
from enum import Enum
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict

import numpy as np

from forebay._typing import F64, JSON, NDArray
from forebay.options import Lane, ShuffleSpec

if TYPE_CHECKING:
    import pandas as pd  # (not imported at run time: to_pandas imports it)

SqlValue: TypeAlias = int | float | str | bool | None
"""A value as `PlanView.sql` takes and returns it."""

PICTURE_PX = 0.19e6
"""NVDEC default (RTX 2060 SUPER, 3 sessions; `python -m forebay.tools.calibrate` measures yours): fixed per-picture cost in equivalent pixels."""
NVDEC_FPS_720P = 1227.0
"""NVDEC default (RTX 2060 SUPER, 3 sessions): H.264 frames/s at 720p."""


class Ceiling(TypedDict):
    """The IO-free limit measured by `Pipeline.ceiling()`.

    Attributes:
        step_ms: Milliseconds per step with nothing read or decoded.
        samples_per_s: The same as a rate; speeding the loader past it gains nothing.
        batch: Samples per batch.
        with_step: Whether a training `step` was run (else: the delivery rate of cached batches).
        maps: Number of `.map` transforms applied each step.
    """

    step_ms: float
    samples_per_s: float
    batch: int
    with_step: bool
    maps: int


class Estimate(TypedDict):
    """The result of `PlanView.estimate()`: per-step times and the throughput model.

    Attributes:
        io_ms: Per-step IO time (ms).
        decode_ms: Per-step decode time (ms).
        h2d_ms: Per-step host-to-GPU time (ms).
        bound_ms: Per-step time of the slowest stage, for plotting.
        samples_per_s: Throughput over the viewed steps: the binding stage's rate.
        stage_samples_per_s: Each stage's own samples/s (`io`, `decode`, `train`, `h2d`), so you can
            see where speedups stop paying.
        binding: The stage whose summed time is largest.
        model: The model's parameters (`nvdec` source, `latency_ms`, `bandwidth_gbps`, `concurrency`,
            `decode_ms_per_sample`, `decode_threads`, `step_ms`).
    """

    io_ms: F64
    decode_ms: F64
    h2d_ms: F64
    bound_ms: F64
    samples_per_s: float
    stage_samples_per_s: dict[str, float]
    binding: str
    model: dict[str, str | float | int | None]


class EstimateKw(TypedDict, total=False):
    """The keyword arguments of `PlanView.estimate` (what `Pipeline.tradeoffs` passes on)."""

    latency_ms: float | None
    bandwidth_gbps: float | None
    concurrency: int | None
    decode_ms_per_sample: float | None
    decode_threads: int
    step_ms: float | None
    decode_ms_per_audio_second: float | None
    h2d_gbps: float | None


class PlanView:
    """Planned samples and steps as columns of NumPy arrays. Create one with `Pipeline.plan_view()`.

    Use a view for plots, plan comparisons and throughput estimates. `samples` has one entry per planned sample
    and `steps` one per step. Every lane's samples have `step`, `slot`, `position` and `epoch`; the other columns
    depend on the lane, `kind`.

    **Image** (`Lane.IMAGE`)

    | samples | meaning |
    |---|---|
    | `unit`, `row` | the planned unit, and the first dataset row it reads |
    | `rows` | the rows read: more than one for clips of frames |
    | `label`, `bytes` | the label and the bytes read |
    | `copy` | in a window plan, which use of the row this is within the epoch |

    | steps | meaning |
    |---|---|
    | `samples`, `reads`, `bytes`, `gets` | the step's samples, reads, bytes and GET requests |
    | `merge_group` | the first step of the merge group whose GET requests also carry this step's reads |
    | `fetched` | merged GET requests divided between the steps they serve, by bytes; in a window plan, a window's block reads count at its first step |
    | `window`, `well_formed` | the window, and whether the batch satisfies the plan's rule |

    **Audio** (`Lane.AUDIO`)

    | samples | meaning |
    |---|---|
    | `row`, `bucket`, `bytes` | the row, its duration bucket and its bytes |
    | `duration` | the clip's duration in the manifest, in seconds |
    | `seconds` | the seconds delivered, after cutting to `max_seconds` or the window |
    | `pool_hit` | whether the host decoded pool served the clip |

    | steps | meaning |
    |---|---|
    | `bucket`, `samples`, `reads`, `bytes`, `gets`, `fetched` | as for images |
    | `batch_seconds` | the length `T` of the `[B, C, T]` batch, in seconds |
    | `audio_seconds`, `padded_seconds` | the seconds of audio, and of padding, in the batch |
    | `pool_hits` | the uses served by the host decoded pool (`Tuning(decoded_pool_mb=)`) |
    | `decoded_seconds` | the seconds of audio the step decodes: whole files for the clips the pool misses, since the lane decodes a file whole before cutting its window |

    **Tensor** (`Lane.TENSOR`)

    | samples | meaning |
    |---|---|
    | `row`, `bytes` | the row and its bytes |
    | `label` | the dataset's `label` column, or -1 without one |
    | `ok` | whether every tensor has the configured size |

    | steps | meaning |
    |---|---|
    | `samples`, `reads`, `bytes`, `fetched` | as for images |
    | `gets` | one GET request per `part_size` segment of each tensor, because the lane streams tensors one at a time |

    **Tokens** (`Lane.TOKENS`)

    | samples | meaning |
    |---|---|
    | `source`, `source_epoch` | the window's source, and its pass over that source |
    | `window` | the window's index in its source's stream (all epochs) |
    | `token`, `row` | its first token in the source's stream, and the row (shard) that holds it |
    | `chunk`, `bytes` | the chunk it is read with, and its bytes |

    | steps | meaning |
    |---|---|
    | `samples` | the batch |
    | `reads`, `gets` | the chunks first read for the step, one GET each |
    | `bytes`, `fetched` | the bytes of those chunks |

    **Video** (`Lane.VIDEO`)

    | samples | meaning |
    |---|---|
    | `unit`, `row`, `copy`, `bucket` | the unit, the video's row, the use of the row, and the size bucket |
    | `lo`, `hi` | the unit's span, in seconds |
    | `draw` | the clip's draw, in `[0, 1)` |
    | `duration`, `width`, `height` | the video's |
    | `ok`, `t0`, `span` | with `resolve=True`: whether the clip can be planned, its start and its span, in seconds |
    | `frames`, `decoded`, `decoded_upper` | with `resolve=True`: the frames shown, the frames the lane decodes, and every packet of the clip's GOP groups as an upper bound. `decoded` is exact where `decoded_exact` is set, from the clip's media, and scaled from that sample elsewhere |
    | `gets`, `bytes`, `aligned`, `short` | with `resolve=True`: GET requests, bytes, whether the clip starts on a keyframe, and whether the video is shorter than the clip |

    | steps | meaning |
    |---|---|
    | `bucket`, `samples` | the step's bucket and samples |
    | `decoded`, `decoded_px`, `gets`, `bytes`, `fetched` | decoded frames and pixels, GET requests and bytes; 0 unless `resolve=True` |

    ```python
    view = pipe.plan_view(steps=500)              # inspect the plan on the CPU
    view.sql("SELECT label, COUNT(*) n FROM samples GROUP BY label ORDER BY n DESC LIMIT 5")
    view.save("plan")                             # Parquet: samples, steps, meta (+ estimate)
    view.samples["label"], view.steps["gets"]     # numpy columns (pandas: view.to_pandas())
    view.summary()                                # distribution + request numbers
    view.estimate(latency_ms=25, bandwidth_gbps=1, concurrency=64, decode_ms_per_sample=0.5)
    pipe.plan_view(shuffle=forebay.Runs(64)).summary() # compare another plan
    ```

    Args:
        samples: One column per field, one entry per planned sample (stored as numpy arrays).
        steps: One column per field, one entry per planned step (stored as numpy arrays).
        source: The dataset URI.
        batch: Samples per batch (per rank).
        shuffle: The shuffle the plan used.
        epoch_samples: Samples in one epoch.
        ceiling: The IO-free limit from `Pipeline.ceiling()`, if it ran.
        kind: The lane the columns describe.
        resolved: Whether the video columns for requests and decoding were filled in (`resolve=True`).

    Attributes:
        names: For each attribute joined in by `Pipeline.plan_view(columns=)`, the category name of each
            code.
    """

    def __init__(self, samples: Mapping[str, Sequence[Any] | NDArray], steps: Mapping[str, Sequence[Any] | NDArray], *,
                 source: str, batch: int, shuffle: ShuffleSpec, epoch_samples: int,
                 ceiling: Ceiling | None = None, kind: Lane = Lane.IMAGE, resolved: bool = True) -> None:
        self.samples: dict[str, NDArray] = {k: np.asarray(v) for k, v in samples.items()}
        self.steps: dict[str, NDArray] = {k: np.asarray(v) for k, v in steps.items()}
        self.names: dict[str, Sequence[int | str]] = {}
        self.source, self.batch, self.shuffle = source, batch, shuffle
        self.kind, self.resolved = Lane.of(kind, "PlanView(kind=)"), resolved
        self.epoch_samples = epoch_samples
        self.ceiling = ceiling
        #: The plan's intended uses per label (`Pipeline.plan_view` sets it), for `labels_missing`.
        self.intended: Callable[[], NDArray | None] | None = None

    def __repr__(self) -> str:
        s = self.summary()
        reads = (f"{s['gets_per_sample']:.2f} GETs / sample, {s['mb_per_get']:.2f} MB / GET" if "gets_per_sample" in s
                 else "requests: resolve=True")
        return f"PlanView({self.kind.value}: {self.source}, shuffle={self.shuffle!r}, {s['steps']} steps x {self.batch}: {reads})"

    def tables(self, estimate: Estimate | None = None) -> dict[str, dict[str, Any]]:
        """Return the view as tables for SQL, mapping each table's name to its columns.

        The tables are:

        - `samples` and `steps`, the view's columns;
        - `meta`, one row holding the kind, source, batch, shuffle, `resolved` and `epoch_samples`, the ceiling's fields
          as `ceiling.step_ms` and so on, and the summary's as `summary.gets_per_sample` and so on, with nested values
          named like `summary.duration_s.50`;
        - `estimate`, when an estimate is given: one row per step with `step`, `io_ms`, `decode_ms` and `bound_ms`. Its
          model and per-stage rates are added to `meta` as `estimate.*`.

        Args:
            estimate: A `PlanView.estimate()` result to include.

        Returns:
            Each table's name mapped to its columns.
        """
        meta: dict[str, Any] = {"kind": self.kind.value, "source": self.source, "batch": self.batch,
                                "shuffle": self.shuffle.value, "resolved": self.resolved,
                                "epoch_samples": self.epoch_samples}
        _flatten(meta, "ceiling", dict(self.ceiling) if self.ceiling else {})
        _flatten(meta, "summary", self.summary())
        out: dict[str, dict[str, Any]] = {"samples": self.samples, "steps": self.steps}
        if estimate is not None:
            out["estimate"] = {"step": self.steps["step"],
                               **{k: np.asarray(estimate[k], float) for k in ("io_ms", "decode_ms", "bound_ms")}}
            _flatten(meta, "estimate", {k: estimate[k] for k in ("samples_per_s", "stage_samples_per_s", "binding",
                                                                   "model")})
        out["meta"] = {k: _column(v) for k, v in meta.items()}
        return out

    def sql(self, query: str, *params: SqlValue) -> list[dict[str, SqlValue]]:
        """Run a SQL query on the view and return the rows as dicts.

        Tables are `samples`, `steps` and `meta` (see `tables`). The engine is DataFusion (`forebay.sql`), whose
        dialect is close to PostgreSQL's; quote column names with dots, as in `"image.len"`.

        Args:
            query: The SQL, with `?` placeholders.
            *params: Values for the placeholders.

        Returns:
            One dict per row, keyed by column name.
        """
        from forebay import sql

        return sql.query(query, self.tables(), params)

    def save(self, path: str, estimate: Estimate | None = None) -> str:
        """Write the view's tables, as `tables` returns them, as Parquet files named `<path>/<table>.parquet`.

        Any Parquet reader opens them: DuckDB, pandas, Polars, or Forebay's own
        `forebay.sql.query(..., parquet={"samples": [f"{path}/samples.parquet"]})`.

        Args:
            path: The directory to write. It is created if it is missing, and its tables are replaced.
            estimate: A `PlanView.estimate()` result to store as the `estimate` table.

        Returns:
            `path`.
        """
        from forebay import sql

        os.makedirs(path, exist_ok=True)
        tables = self.tables(estimate)
        for name in tables:
            target = os.path.join(os.path.abspath(path), f"{name}.parquet")
            if os.path.exists(target):
                os.unlink(target)
            sql.query_table(f"COPY {name} TO {sql.literal(target)} STORED AS PARQUET", {name: tables[name]})
        return path

    def to_pandas(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return `(samples, steps)` as pandas DataFrames (imports pandas)."""
        import pandas as pd

        return pd.DataFrame(self.samples), pd.DataFrame(self.steps)

    def summary(self) -> JSON:
        """Summarise the sample distribution and the request numbers of the viewed steps.

        Returns:
            A dict whose keys depend on the pipeline: labels for images, durations / buckets / padding
            for audio, clip draws and decode work for video. Always `steps`, `samples`, `epochs`,
            `epoch_fraction` and `distinct_units`; request numbers (`gets_per_step`,
            `gets_per_sample`, `mb_per_get`, `over_read`) when the plan has them; with labels, `labels_missing`:
            the labels the plan uses that the viewed steps never reach.
        """
        sm, st = self.samples, self.steps
        n, steps = len(sm["step"]), len(st["step"])
        out = {
            "steps": steps,
            "samples": n,
            "epochs": sorted(set(int(e) for e in np.unique(sm["epoch"]))) if n else [],
            "epoch_fraction": n / max(self.epoch_samples, 1),
        }
        key = "unit" if "unit" in sm else "row"
        out["distinct_units"] = int(len(np.unique(sm[key]))) if n else 0
        if "label" in sm and n and (sm["label"] >= 0).any():
            labels = sm["label"]
            per_batch = [len(np.unique(labels[sm["step"] == s])) for s in st["step"][: min(steps, 200)]]
            counts = np.bincount(labels - labels.min())
            counts = counts[counts > 0]
            p = counts / counts.sum()
            out.update(labels=int(len(counts)), label_entropy_bits=float(-(p * np.log2(p)).sum()),
                       labels_per_batch_mean=float(np.mean(per_batch)))
            want = self.intended() if self.intended is not None else None
            if want is not None:  # (labels the plan uses that the viewed steps never reach)
                out["labels_missing"] = int(np.setdiff1d(np.flatnonzero(np.asarray(want) > 0), labels).size)
        if "bucket" in st and n:
            b, c = np.unique(st["bucket"], return_counts=True)
            out["batches_per_bucket"] = {int(k): int(v) for k, v in zip(b, c)}
        if self.kind is Lane.AUDIO and n:
            d = sm["duration"][~np.isnan(sm["duration"])]
            if len(d):
                out["duration_s"] = {q: float(np.percentile(d, q)) for q in (5, 50, 95)}
            total = float(st["samples"] @ st["batch_seconds"])
            out.update(audio_seconds=float(st["audio_seconds"].sum()),
                       padded_fraction=float(st["padded_seconds"].sum()) / max(total, 1e-9))
        if self.kind is Lane.VIDEO and n:
            d = sm["duration"][~np.isnan(sm["duration"])]
            if len(d):
                out["video_duration_s"] = {q: float(np.percentile(d, q)) for q in (5, 50, 95)}
            out["repeats_per_video_mean"] = n / max(len(np.unique(sm["row"])), 1)
            if self.resolved:
                ok = sm["ok"]
                out.update(unplannable=int((~ok).sum()), aligned_fraction=float(sm["aligned"][ok].mean()) if ok.any() else 0.0,
                           short_fraction=float(sm["short"][ok].mean()) if ok.any() else 0.0,
                           decoded_per_shown=float(sm["decoded"][ok].sum() / max(sm["frames"][ok].sum(), 1)),
                           decoded_px_per_step=float(st["decoded_px"].mean()))
        if "bytes" in sm and n and (self.kind is not Lane.VIDEO or self.resolved):
            out["bytes_per_sample"] = {q: float(np.percentile(sm["bytes"], q)) for q in (5, 50, 95)}
        if "gets" in st and (self.kind is not Lane.VIDEO or self.resolved):
            gets, fetched = float(st["gets"].sum()), float(st["fetched"].sum())
            out.update(gets_per_step=gets / max(steps, 1), gets_per_sample=gets / max(n, 1),
                       mb_per_get=fetched / max(gets, 1) / 1e6,
                       over_read=fetched / max(float(st["bytes"].sum()), 1) - 1)
        return out

    def estimate(self, latency_ms: float | None = None, bandwidth_gbps: float | None = None,
                 concurrency: int | None = None, decode_ms_per_sample: float | None = None,
                 decode_threads: int = 1, step_ms: float | None = None,
                 decode_ms_per_audio_second: float | None = None, h2d_gbps: float | None = None) -> Estimate:
        """Estimate the throughput of the viewed steps.

        The loader is pipelined: reads are prefetched, and decoding and upload overlap training. Over the viewed steps
        it therefore runs at the pace of its slowest stage, the stage whose time summed over the steps is largest. The
        per-step times are returned too, for plotting. Each stage's time per step is modelled as follows.

        - **IO**: the step's GET requests spread over `concurrency` streams, each paying `latency_ms`, plus its fetched
          bytes at `bandwidth_gbps`. The defaults depend on the source: 25 ms, 1 GB/s and 64 streams for object
          storage, and 0.1 ms, 3 GB/s and 16 streams for local files.
        - **Decode**: the samples multiplied by `decode_ms_per_sample` and divided by `decode_threads`. For a resolved
          video view without that cost, the NVDEC cost is modelled per frame, a fixed cost plus a cost per pixel, from
          this machine's calibration (`python -m forebay.tools.calibrate`) or from defaults measured on an RTX 2060
          SUPER. For audio, `decode_ms_per_audio_second` is applied to the seconds the step decodes,
          `decoded_seconds`, which counts whole files and nothing for decoded-pool hits; FLAC takes about 0.27 ms per
          audio second per thread on a Ryzen 5 3600. For patches, the samples are multiplied by `decode_ms_per_sample`
          and by the share of each patch's chunks that must be decompressed, with pool hits free. Without a cost, decode
          is not modelled, and `explain()` reports the measured cost instead.
        - **Host to GPU**: the bytes at `h2d_gbps`. Tensor lanes copy their bytes across PCIe as they are read.
        - **Training**: `step_ms`, by default the measured `Pipeline.ceiling()`.

        Args:
            latency_ms: The latency of each request. The default depends on the source, as above.
            bandwidth_gbps: The fetch bandwidth, in GB/s. The default depends on the source.
            concurrency: The requests in flight. The default depends on the source.
            decode_ms_per_sample: The decode time per sample per thread, in ms. `None` models video and leaves the
                other lanes unmodelled.
            decode_threads: The decode threads that share the per-sample cost.
            step_ms: The training time per step, in ms. `None` uses the measured ceiling, or 0 without one.
            decode_ms_per_audio_second: The audio decode time per second of audio per thread, in ms.
            h2d_gbps: The host-to-GPU bandwidth, in GB/s. The default is this machine's calibrated pinned bandwidth,
                or 12.

        Returns:
            An `Estimate`: per-step arrays `io_ms`, `decode_ms`, `h2d_ms` and `bound_ms`, the overall `samples_per_s`,
            the `binding` stage, and each stage's own samples/s.

        Raises:
            ValueError: A video view was not planned with `resolve=True`, and no `decode_ms_per_sample` is given.
        """
        remote = "://" in self.source
        lat = latency_ms if latency_ms is not None else (25.0 if remote else 0.1)
        bw = (bandwidth_gbps if bandwidth_gbps is not None else (1.0 if remote else 3.0)) * 1e9
        conc = concurrency or (64 if remote else 16)
        st = self.steps
        nvdec_src: str | None = None
        io = st["gets"] / conc * lat + st["fetched"] / bw * 1e3
        if self.kind is Lane.VIDEO and not self.resolved and decode_ms_per_sample is None:
            raise ValueError("video estimates need plan_view(resolve=True) (requests and decode work)")
        if decode_ms_per_sample is not None:
            dec = st["samples"] * decode_ms_per_sample / decode_threads
            if "chunks" in st and "pool_hits" in st:  # patches: decompression scales with chunks
                dec = dec * (st["chunks"] - st["pool_hits"]) / np.maximum(st["chunks"], 1)
            elif "pool_hits" in st and self.kind is Lane.IMAGE:  # images: hits are not decoded
                dec = dec * (st["samples"] - st["pool_hits"]) / np.maximum(st["samples"], 1)
        elif self.kind is Lane.VIDEO:
            pp, ref_px, fps, nvdec_src = _nvdec()
            dec = (st["decoded"] * pp + st["decoded_px"]) / ((pp + ref_px) * fps) * 1e3
        elif self.kind is Lane.AUDIO and decode_ms_per_audio_second is not None:
            # Whole files of the decoded-pool misses (the lane decodes a file whole, then cuts).
            secs = st["decoded_seconds"] if "decoded_seconds" in st else st["audio_seconds"]
            dec = secs * decode_ms_per_audio_second / decode_threads
        else:
            dec = np.zeros_like(io)
        if self.kind is Lane.TENSOR:
            h2d = st["bytes"] / ((h2d_gbps or _h2d_gbps()) * 1e9) * 1e3
        else:
            h2d = np.zeros_like(io)
        train = step_ms if step_ms is not None else (self.ceiling["step_ms"] if self.ceiling else None)
        tr = np.full_like(io, train if train is not None else 0.0)
        bound = np.maximum(np.maximum(np.maximum(io, dec), tr), h2d)
        samples = float(st["samples"].sum())

        def rate(ms: NDArray) -> float:
            t = float(np.sum(ms))
            return samples / (t / 1e3) if t > 0 else math.inf

        stages = {"io": rate(io), "decode": rate(dec), "train": rate(tr), "h2d": rate(h2d)}
        binding = min(stages, key=lambda k: stages[k])
        return {
            "io_ms": io, "decode_ms": dec, "h2d_ms": h2d, "bound_ms": bound,
            "samples_per_s": stages[binding],
            "stage_samples_per_s": stages,
            "binding": binding,
            "model": {"nvdec": nvdec_src if self.kind is Lane.VIDEO and decode_ms_per_sample is None else None,
                      "latency_ms": lat, "bandwidth_gbps": bw / 1e9, "concurrency": conc,
                      "decode_ms_per_sample": decode_ms_per_sample, "decode_threads": decode_threads,
                      "step_ms": train},
        }


def _nvdec() -> tuple[float, float, float, str]:
    """Return (fixed per-picture cost in pixels, reference pixels, reference frames/s, source).

    Per-frame NVDEC time at px is (fixed + px) / (fixed + ref_px) / ref_fps. The reference is your
    videos' rate when calibrated with --video (bitrate matters, not only pixels), else the
    synthetic 720p clips, else the RTX 2060 SUPER defaults."""
    try:
        from forebay.tools import calibrate

        c = calibrate.load()
    except Exception:
        c = None
    pp = (c or {}).get("picture_px") or PICTURE_PX
    if c and c.get("nvdec_files"):
        f = c["nvdec_files"]
        return pp, f["px"], f["fps"], f"calibrated on {f['files']} of your videos"
    if c and c.get("nvdec_fps_720p"):
        return pp, 1280 * 720, c["nvdec_fps_720p"], "calibrated on synthetic 720p (calibrate --video for yours)"
    return pp, 1280 * 720, NVDEC_FPS_720P, "defaults (RTX 2060 SUPER, synthetic 720p)"


def _flatten(out: dict[str, Any], prefix: str, d: Mapping[str, Any]) -> None:
    """Add `d`'s values to `out` as `prefix.key` (nested mappings as `prefix.key.sub`; lists as text)."""
    for k, v in d.items():
        if isinstance(v, Mapping):
            _flatten(out, f"{prefix}.{k}", v)
        else:
            out[f"{prefix}.{k}"] = v


def _column(v: Any) -> Any:
    """One meta value as a one-row column."""
    if isinstance(v, (bool, np.bool_)):
        return np.asarray([v], bool)
    if isinstance(v, (int, np.integer)):
        return np.asarray([v], np.int64)
    if isinstance(v, (float, np.floating)):
        return np.asarray([v], np.float64)
    return [None if v is None else v.value if isinstance(v, Enum) else str(v)]


def _h2d_gbps() -> float:
    """Pinned host -> GPU GB/s: this machine's calibration, else 12 (PCIe 3 x16)."""
    try:
        from forebay.tools import calibrate

        c = calibrate.load()
    except Exception:
        c = None
    return (c or {}).get("h2d_gbps") or 12.0
