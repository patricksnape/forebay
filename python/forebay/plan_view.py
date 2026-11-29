"""What a pipeline will read, as columns: for plots, comparisons and throughput estimates.

    view = pipe.plan_view(steps=500)              # no IO, no GPU
    view.sql("SELECT label, COUNT(*) n FROM samples GROUP BY label ORDER BY n DESC LIMIT 5")
    view.save("plan.sqlite")                      # tables samples, steps, meta (+ estimate); sqlite3 CLI
    view.samples["label"], view.steps["gets"]     # numpy columns (pandas: view.to_pandas())
    view.summary()                                # distribution + request numbers
    view.estimate(latency_ms=25, bandwidth_gbps=1, concurrency=64, decode_ms_per_sample=0.5)
    pipe.plan_view(shuffle=forebay.Runs(64)).summary()   # compare another plan

Columns by pipeline (view.kind, a forebay.Lane):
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

import json
import math
import sqlite3
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict

import numpy as np

from forebay._typing import F64, JSON, NDArray
from forebay.options import Lane, ShuffleSpec

if TYPE_CHECKING:
    import pandas as pd  # (not imported at run time: to_pandas imports it)

SqlValue: TypeAlias = int | float | str | bytes | None
"""A SQLite value as `PlanView.sql` returns it."""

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
    """What a pipeline will read, as columns, from `Pipeline.plan_view()` (no IO, no GPU).

    For plots, comparisons and throughput estimates. `samples` and `steps` are dicts of numpy
    columns (one row per planned sample, one per step). The columns depend on the lane, `kind`:

    - `Lane.IMAGE`. samples: `step`, `slot`, `position`, `epoch`, `unit` (planned unit), `row` (first
      dataset row read), `rows` (rows read: clip frames), `label`, `bytes`, `copy` (window plans:
      which use of the row this epoch). steps: `step`, `merge_group` (first step of the merge group
      its reads go out with), `samples`, `reads`, `bytes`, `gets`, `fetched` (merged GETs split
      between the steps they serve, by bytes; window plans: a window's block reads at its first
      step), `window`, `well_formed` (the batch satisfies the rule).
    - `Lane.AUDIO`. samples: `step`, `slot`, `position`, `epoch`, `row`, `bucket`, `duration`
      (manifest, s), `seconds` (delivered: cut to `max_seconds` or the window), `bytes`. steps:
      `step`, `bucket`, `samples`, `reads`, `bytes`, `gets`, `fetched`, `batch_seconds` (T of the
      `[B, C, T]` batch), `audio_seconds`, `padded_seconds`, `pool_hits` and `decoded_seconds`
      (`Tuning(decoded_pool_mb)`: uses served from the host decoded pool; samples `pool_hit`).
    - `Lane.TENSOR`. samples: `step`, `slot`, `position`, `epoch`, `row`, `label` (the dataset's
      `label` column, -1 without one), `bytes`, `ok` (every tensor has the configured size). steps:
      `step`, `samples`, `reads`, `bytes`, `gets` (one per `part_size` segment of each tensor: the
      lane streams tensors one by one), `fetched`.
    - `Lane.VIDEO`. samples: `step`, `slot`, `position`, `epoch`, `unit`, `row` (video), `copy`,
      `bucket`, `lo` / `hi` (the unit's span, s), `draw` (clip draw in `[0, 1)`), `duration` /
      `width` / `height` (the video's), and with `resolve=True`: `ok` (plannable), `t0`, `span` (s),
      `frames` (shown), `decoded` (frames the lane decodes: exact where `decoded_exact`, from the
      clip's media; else scaled by the sampled share), `decoded_upper` (every packet of the clip's
      GOP groups), `gets`, `bytes`, `aligned` (keyframe start), `short`. steps: `step`, `bucket`,
      `samples`, `decoded`, `decoded_px`, `gets`, `bytes`, `fetched` (resolved columns are 0 unless
      `resolve=True`).

    ```python
    view = pipe.plan_view(steps=500)              # no IO, no GPU
    view.sql("SELECT label, COUNT(*) n FROM samples GROUP BY label ORDER BY n DESC LIMIT 5")
    view.save("plan.sqlite")                      # tables samples, steps, meta (+ estimate); sqlite3 CLI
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
        kind: The lane the columns describe; video request and decode columns need `resolve=True`.
        resolved: Whether the video request / decode columns were resolved.

    Attributes:
        names: Category names of the attributes joined in by `Pipeline.plan_view(columns=)`: column
            to the name per code.
    """

    def __init__(self, samples: Mapping[str, Sequence[Any] | NDArray], steps: Mapping[str, Sequence[Any] | NDArray], *,
                 source: str, batch: int, shuffle: ShuffleSpec, epoch_samples: int,
                 ceiling: Ceiling | None = None, kind: Lane = Lane.IMAGE, resolved: bool = True) -> None:
        self.samples: dict[str, NDArray] = {k: np.asarray(v) for k, v in samples.items()}
        self.steps: dict[str, NDArray] = {k: np.asarray(v) for k, v in steps.items()}
        self.names: dict[str, Sequence[int | str]] = {}
        self._db: sqlite3.Connection | None = None
        self.source, self.batch, self.shuffle = source, batch, shuffle
        self.kind, self.resolved = Lane.of(kind, "PlanView(kind=)"), resolved
        self.epoch_samples = epoch_samples
        self.ceiling = ceiling

    def __repr__(self) -> str:
        s = self.summary()
        reads = (f"{s['gets_per_sample']:.2f} GETs / sample, {s['mb_per_get']:.2f} MB / GET" if "gets_per_sample" in s
                 else "requests: resolve=True")
        return f"PlanView({self.kind.value}: {self.source}, shuffle={self.shuffle!r}, {s['steps']} steps x {self.batch}: {reads})"

    def to_sqlite(self, path: str = ":memory:", estimate: Estimate | None = None) -> sqlite3.Connection:
        """Return the view as a SQLite database.

        Tables: `samples` and `steps` (the columns), `meta` (key, value: kind, source, batch, shuffle,
        resolved, epoch_samples, ceiling, summary as JSON) and, given an estimate, `estimate` (step,
        io_ms, decode_ms, bound_ms) with its model parameters in `meta`.

        Args:
            path: A file to keep the database in (default: in memory).
            estimate: A `PlanView.estimate()` result to store.

        Returns:
            The open connection.
        """
        con = sqlite3.connect(path)
        con.executescript("DROP TABLE IF EXISTS samples; DROP TABLE IF EXISTS steps; "
                          "DROP TABLE IF EXISTS meta; DROP TABLE IF EXISTS estimate;")
        for name, cols in (("samples", self.samples), ("steps", self.steps)):
            _table(con, name, cols)
            con.execute(f"CREATE INDEX {name}_step ON {name}(step)")
        meta: dict[str, object] = {"kind": self.kind.value, "source": self.source, "batch": self.batch, "shuffle": self.shuffle.value,
                "resolved": self.resolved, "epoch_samples": self.epoch_samples, "ceiling": self.ceiling,
                "summary": self.summary()}
        if estimate is not None:
            _table(con, "estimate", {"step": self.steps["step"], **{k: estimate[k] for k in ("io_ms", "decode_ms", "bound_ms")}})
            meta["estimate"] = {k: estimate[k] for k in ("samples_per_s", "stage_samples_per_s", "binding", "model")}
        con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        con.executemany("INSERT INTO meta VALUES (?, ?)", [(k, json.dumps(v, default=_json)) for k, v in meta.items()])
        con.commit()
        return con

    def sql(self, query: str, *params: SqlValue) -> list[dict[str, SqlValue]]:
        """Run a SQL query on the view and return the rows as dicts.

        Tables are `samples`, `steps` and `meta` (see `to_sqlite`). The database is built once, so
        there is no `estimate` table here; `save(estimate=...)` writes one to a file.

        Args:
            query: The SQL, with `?` placeholders.
            *params: Values for the placeholders.

        Returns:
            One dict per row, keyed by column name.
        """
        if self._db is None:
            self._db = self.to_sqlite()
        cur = self._db.execute(query, params)
        names = [d[0] for d in cur.description or ()]
        return [dict(zip(names, row)) for row in cur.fetchall()]

    def save(self, path: str, estimate: Estimate | None = None) -> str:
        """Write the view to a SQLite file (see `to_sqlite`).

        Args:
            path: The file to write.
            estimate: A `PlanView.estimate()` result to store as the `estimate` table.

        Returns:
            `path`.
        """
        self.to_sqlite(path, estimate=estimate).close()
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
            `gets_per_sample`, `mb_per_get`, `over_read`) when the plan has them.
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
        """Model the throughput of the viewed steps.

        The loader is pipelined (reads prefetch, decode and upload overlap training), so over the
        viewed steps it runs at its slowest stage's total: the stage whose summed time is largest
        binds. Per-step times are returned for plotting.

        - IO per step: its GETs over `concurrency` streams, each paying `latency_ms`, plus its fetched
          bytes at `bandwidth_gbps`. Defaults by source: object storage 25 ms, 1 GB/s, 64 streams;
          local files 0.1 ms, 3 GB/s, 16.
        - Decode per step: samples x `decode_ms_per_sample` / `decode_threads`. Video (resolved), when
          not given: NVDEC frames x (fixed + pixels) from this machine's calibration
          (`python -m forebay.tools.calibrate`) or the RTX 2060 SUPER defaults. Audio: also
          `decode_ms_per_audio_second` (FLAC ~0.27 ms per audio second per thread, Ryzen 5 3600) over
          the seconds it decodes (`decoded_seconds`: whole files, decoded-pool hits free). Patches:
          samples x `decode_ms_per_sample` x the share of a patch's chunks decompressed (pool hits
          free). `None`: not modelled; `explain()` reports the measured cost.
        - Host to GPU per step (tensors: their bytes cross PCIe as read): bytes at `h2d_gbps`.
        - Training per step: `step_ms`, default the measured `Pipeline.ceiling()`.

        Args:
            latency_ms: Per-request latency. Default by source (see above).
            bandwidth_gbps: Fetch bandwidth in GB/s. Default by source.
            concurrency: Requests in flight. Default by source.
            decode_ms_per_sample: Decode time per sample in ms (per thread). `None`: modelled for
                video, otherwise not modelled.
            decode_threads: Decode threads the per-sample cost is divided over.
            step_ms: Training time per step in ms. `None`: the measured ceiling's, else 0.
            decode_ms_per_audio_second: Audio decode ms per audio second per thread.
            h2d_gbps: Host-to-GPU bandwidth in GB/s. Default: this machine's calibrated pinned
                bandwidth, else 12.

        Returns:
            An `Estimate`: per-step `io_ms` / `decode_ms` / `h2d_ms` / `bound_ms` arrays,
            `samples_per_s`, the `binding` stage, and each stage's own samples/s.

        Raises:
            ValueError: A video view that was not planned with `resolve=True` and no
                `decode_ms_per_sample`.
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


def _table(con: sqlite3.Connection, name: str, cols: Mapping[str, Sequence[Any] | NDArray]) -> None:
    names = list(cols)
    types = {k: "INTEGER" if np.asarray(v).dtype.kind in "biu" else "REAL" if np.asarray(v).dtype.kind == "f"
             else "TEXT" for k, v in cols.items()}
    con.execute(f"CREATE TABLE {name} ({', '.join(f'\"{k}\" {types[k]}' for k in names)})")
    def values(v: Sequence[Any] | NDArray) -> list[Any]:
        a = np.asarray(v)
        # SQLite integers are signed 64-bit: uint64 columns (per-sample seeds) are stored as their int64 bit
        # pattern (`value & 0xFFFFFFFFFFFFFFFF` in SQL, or `.astype(np.uint64)` in numpy, gives them back).
        out: list[Any] = (a.view(np.int64) if a.dtype == np.uint64 else a).tolist()
        return out

    rows = zip(*(values(cols[k]) for k in names))
    con.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(names))})", rows)


def _json(o: object) -> object:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and math.isinf(o):
        return None
    raise TypeError(type(o))


def _h2d_gbps() -> float:
    """Pinned host -> GPU GB/s: this machine's calibration, else 12 (PCIe 3 x16)."""
    try:
        from forebay.tools import calibrate

        c = calibrate.load()
    except Exception:
        c = None
    return (c or {}).get("h2d_gbps") or 12.0
