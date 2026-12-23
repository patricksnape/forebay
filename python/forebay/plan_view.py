"""What a pipeline will read, as columns: for plots, comparisons and throughput estimates.

    view = plan.view(steps=500)                 # inspect the plan on the CPU
    view.sql("SELECT label, COUNT(*) n FROM samples GROUP BY label ORDER BY n DESC LIMIT 5")
    view.save("plan")                             # Parquet: samples, steps, meta (+ estimate)
    view.samples["label"], view.steps["gets"]     # numpy columns (pandas: view.to_pandas())
    view.summary()                                # distribution + request numbers
    view.estimate(latency_ms=25, bandwidth_gbps=1, concurrency=64, decode_ms_per_sample=0.5)
    plan.view(shuffle=forebay.Runs(64)).summary()      # compare another plan

Columns by pipeline (view.kind, a forebay.options.ViewKind):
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
  bytes, gets (one per part_size segment of each tensor: the engine streams tensors one by one),
  fetched.
- VIDEO. samples: step, slot, position, epoch, unit, row (video), copy, bucket, lo / hi (the
  unit's span, s), draw (clip draw in [0, 1)), duration / width / height (the video's), and with
  resolve=True: ok (plannable), t0, span (s), frames (shown), decoded (frames the engine decodes:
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

from forebay._paths import path_str
from forebay._typing import F64, JSON, NDArray
from forebay.options import ViewKind, ShuffleSpec

if TYPE_CHECKING:
    # Not imported at run time: to_pandas imports it.
    import pandas as pd

SqlValue: TypeAlias = int | float | str | bool | None
"""A value as `PlanView.sql` takes and returns it."""

PICTURE_PX = 0.19e6
"""NVDEC default (RTX 2060 SUPER, 3 sessions; `python -m forebay._calibrate` measures yours):
fixed per-picture cost in equivalent pixels."""
NVDEC_FPS_720P = 1227.0
"""NVDEC default (RTX 2060 SUPER, 3 sessions): H.264 frames/s at 720p."""


class Ceiling(TypedDict):
    """The speed limit measured by [`Pipeline.ceiling`][forebay.Pipeline.ceiling].

    Attributes:
        step_ms: The time per step when nothing is read or decoded.
        samples_per_s: The same limit as a rate.
        batch: The number of samples per batch.
        with_step: Whether your training step was included.
        maps: The number of `.map` functions that ran in each step."""

    step_ms: float
    samples_per_s: float
    batch: int
    with_step: bool
    maps: int


class Estimate(TypedDict):
    """An estimate of throughput, from [`PlanView.estimate`][forebay.plan_view.PlanView.estimate].

    Attributes:
        io_ms: The read time of each step.
        decode_ms: The decode time of each step.
        h2d_ms: The time each step takes to copy to the GPU.
        bound_ms: The time of the slowest stage of each step.
        samples_per_s: The overall rate.
        stage_samples_per_s: The rate each stage could reach alone: `io`, `decode`, `train` and
            `h2d`.
        binding: The stage that limits the overall rate.
        model: The parameters that were used."""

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
    """The samples and steps of a plan, as tables. [`Plan.view`][forebay.Plan.view] returns it.

    ```python
    view = plan.view(steps=500)
    view.summary()  # label counts, requests, bytes
    view.steps["gets"]  # a column, as a NumPy array
    view.sql("SELECT label, COUNT(*) AS n FROM samples GROUP BY label")
    view.save("plan")  # Parquet files
    samples, steps = view.to_pandas()
    ```

    `samples` has one entry per planned sample and `steps` one per step.
    [Querying the plan](../guides/plan-view.md#the-columns-of-each-engine) lists the columns, which
    depend on the kind of data.

    Args:
        samples: The columns of the samples table.
        steps: The columns of the steps table.
        dataset_dir: The directory of the dataset the plan reads.
        batch: The samples per batch on this rank.
        shuffle: The shuffle that was planned.
        epoch_samples: The number of samples in an epoch.
        ceiling: The result of [`Pipeline.ceiling`][forebay.Pipeline.ceiling], if it was measured.
        kind: The kind of data, which decides the columns.
        resolved: For video, whether the columns on decoding and requests were filled in
            (`resolve=True`).

    Attributes:
        names: For each text column added with `plan_view(columns=)`, the values that its codes
            stand for."""

    def __init__(
        self,
        samples: Mapping[str, Sequence[Any] | NDArray],
        steps: Mapping[str, Sequence[Any] | NDArray],
        *,
        dataset_dir: str,
        batch: int,
        shuffle: ShuffleSpec,
        epoch_samples: int,
        ceiling: Ceiling | None = None,
        kind: ViewKind = ViewKind.IMAGE,
        resolved: bool = True,
    ) -> None:
        self.samples: dict[str, NDArray] = {k: np.asarray(v) for k, v in samples.items()}
        self.steps: dict[str, NDArray] = {k: np.asarray(v) for k, v in steps.items()}
        self.names: dict[str, Sequence[int | str]] = {}
        self.dataset_dir, self.batch, self.shuffle = dataset_dir, batch, shuffle
        self.kind, self.resolved = ViewKind.of(kind, "PlanView(kind=)"), resolved
        self.epoch_samples = epoch_samples
        self.ceiling = ceiling
        #: The plan's intended uses per label (`Plan.view` sets it), for `labels_missing`.
        self.intended: Callable[[], NDArray | None] | None = None

    def __repr__(self) -> str:
        s = self.summary()
        reads = (
            f"{s['gets_per_sample']:.2f} GETs / sample, {s['mb_per_get']:.2f} MB / GET"
            if "gets_per_sample" in s
            else "requests: resolve=True"
        )
        return (
            f"PlanView({self.kind.value}: {self.dataset_dir}, shuffle={self.shuffle!r}, "
            f"{s['steps']} steps x {self.batch}: {reads})"
        )

    def tables(self, estimate: Estimate | None = None) -> dict[str, dict[str, Any]]:
        """Return the view as a dict of tables, each a dict of columns.

        - `samples` and `steps` are the view's own tables.
        - `meta` has one row, with the plan's settings, the ceiling (`ceiling_step_ms`, ...) and the
          summary (`summary_gets_per_sample`, ...).
        - `estimate`, when you pass one, has one row per step.

        Args:
            estimate: A result of [`estimate`][forebay.plan_view.PlanView.estimate] to include.

        Returns:
            The tables, by name."""
        meta: dict[str, Any] = {
            "kind": self.kind.value,
            "dataset_dir": self.dataset_dir,
            "batch": self.batch,
            "shuffle": self.shuffle.value,
            "resolved": self.resolved,
            "epoch_samples": self.epoch_samples,
        }
        _flatten(meta, "ceiling", dict(self.ceiling) if self.ceiling else {})
        _flatten(meta, "summary", self.summary())
        out: dict[str, dict[str, Any]] = {"samples": self.samples, "steps": self.steps}
        if estimate is not None:
            out["estimate"] = {
                "step": self.steps["step"],
                **{k: np.asarray(estimate[k], float) for k in ("io_ms", "decode_ms", "bound_ms")},
            }
            _flatten(
                meta,
                "estimate",
                {
                    k: estimate[k]
                    for k in ("samples_per_s", "stage_samples_per_s", "binding", "model")
                },
            )
        out["meta"] = {k: _column(v) for k, v in meta.items()}
        return out

    def sql(self, query: str, *params: SqlValue) -> list[dict[str, SqlValue]]:
        """Run a SQL query on the view and return the rows as dicts.

        Tables are `samples`, `steps` and `meta` (see `tables`). The engine is DataFusion
        (`forebay.sql`), whose dialect is close to PostgreSQL's; quote a column name that is not a
        plain name, as in `"my column"`.

        Args:
            query: The SQL, with `?` placeholders.
            *params: Values for the placeholders.

        Returns:
            One dict per row, keyed by column name.
        """
        from forebay import sql

        return sql.query(query, self.tables(), params)

    def save(self, parquet_dir: str | os.PathLike[str], estimate: Estimate | None = None) -> str:
        """Write the view's tables, as `tables` returns them, to `<parquet_dir>/<table>.parquet`.

        Any Parquet reader opens them: DuckDB, pandas, Polars, or Forebay's own
        `forebay.sql.query(..., parquet={"samples": [f"{parquet_dir}/samples.parquet"]})`.

        Args:
            parquet_dir: The directory to write. It is created if it is missing, and its tables are
                replaced.
            estimate: A `PlanView.estimate()` result to store as the `estimate` table.

        Returns:
            `parquet_dir`.
        """
        parquet_dir = path_str(parquet_dir)
        from forebay import sql

        os.makedirs(parquet_dir, exist_ok=True)
        tables = self.tables(estimate)
        for name in tables:
            target = os.path.join(os.path.abspath(parquet_dir), f"{name}.parquet")
            if os.path.exists(target):
                os.unlink(target)
            sql.query_table(
                f"COPY {name} TO {sql.literal(target)} STORED AS PARQUET", {name: tables[name]}
            )
        return parquet_dir

    def to_pandas(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return `(samples, steps)` as pandas DataFrames (imports pandas)."""
        import pandas as pd

        return pd.DataFrame(self.samples), pd.DataFrame(self.steps)

    def summary(self) -> JSON:
        """Summarise which samples the steps use, and what they read.

        Returns:
            A dict. It always has `steps`, `samples`, `epochs`, `epoch_fraction` and
            `distinct_units`. `gets_per_step`, `gets_per_sample`, `mb_per_get` and `over_read`
            describe the requests. The rest depends on the data, such as label counts for images and
            padding for audio. `labels_missing` lists labels that these steps never reach."""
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
            per_batch = [
                len(np.unique(labels[sm["step"] == s])) for s in st["step"][: min(steps, 200)]
            ]
            counts = np.bincount(labels - labels.min())
            counts = counts[counts > 0]
            p = counts / counts.sum()
            out.update(
                labels=int(len(counts)),
                label_entropy_bits=float(-(p * np.log2(p)).sum()),
                labels_per_batch_mean=float(np.mean(per_batch)),
            )
            want = self.intended() if self.intended is not None else None
            # Labels the plan uses that the viewed steps never reach.
            if want is not None:
                out["labels_missing"] = int(
                    np.setdiff1d(np.flatnonzero(np.asarray(want) > 0), labels).size
                )
        if "bucket" in st and n:
            b, c = np.unique(st["bucket"], return_counts=True)
            out["batches_per_bucket"] = {int(k): int(v) for k, v in zip(b, c)}
        if self.kind is ViewKind.AUDIO and n:
            d = sm["duration"][~np.isnan(sm["duration"])]
            if len(d):
                out["duration_s"] = {q: float(np.percentile(d, q)) for q in (5, 50, 95)}
            total = float(st["samples"] @ st["batch_seconds"])
            out.update(
                audio_seconds=float(st["audio_seconds"].sum()),
                padded_fraction=float(st["padded_seconds"].sum()) / max(total, 1e-9),
            )
        if self.kind is ViewKind.VIDEO and n:
            d = sm["duration"][~np.isnan(sm["duration"])]
            if len(d):
                out["video_duration_s"] = {q: float(np.percentile(d, q)) for q in (5, 50, 95)}
            out["repeats_per_video_mean"] = n / max(len(np.unique(sm["row"])), 1)
            if self.resolved:
                ok = sm["ok"]
                out.update(
                    unplannable=int((~ok).sum()),
                    aligned_fraction=float(sm["aligned"][ok].mean()) if ok.any() else 0.0,
                    short_fraction=float(sm["short"][ok].mean()) if ok.any() else 0.0,
                    decoded_per_shown=float(
                        sm["decoded"][ok].sum() / max(sm["frames"][ok].sum(), 1)
                    ),
                    decoded_px_per_step=float(st["decoded_px"].mean()),
                )
        if "bytes" in sm and n and (self.kind is not ViewKind.VIDEO or self.resolved):
            out["bytes_per_sample"] = {q: float(np.percentile(sm["bytes"], q)) for q in (5, 50, 95)}
        if "gets" in st and (self.kind is not ViewKind.VIDEO or self.resolved):
            gets, fetched = float(st["gets"].sum()), float(st["fetched"].sum())
            used = float(st["bytes"].sum())
            out.update(
                gets_per_step=gets / max(steps, 1),
                gets_per_sample=gets / max(n, 1),
                mb_per_get=fetched / max(gets, 1) / 1e6,
                over_read=fetched / used - 1 if used else 0.0,
            )
        return out

    def estimate(
        self,
        latency_ms: float | None = None,
        bandwidth_gbps: float | None = None,
        concurrency: int | None = None,
        decode_ms_per_sample: float | None = None,
        decode_threads: int = 1,
        step_ms: float | None = None,
        decode_ms_per_audio_second: float | None = None,
        h2d_gbps: float | None = None,
    ) -> Estimate:
        """Estimate the throughput of these steps, from the costs of reading, decoding and training.

        ```python
        # An object store with 25 ms latency, and a 100 ms training step.
        estimate = view.estimate(
            latency_ms=25, bandwidth_gbps=1, concurrency=64, step_ms=100
        )
        print(estimate["samples_per_s"], estimate["binding"])
        ```

        Reading, decoding, copying to the GPU and training overlap, so the slowest of them sets the
        pace. Each stage is modelled as:

        | stage | time per step |
        |---|---|
        | read | requests x `latency_ms` / `concurrency` streams, plus bytes at `bandwidth_gbps` |
        | decode | samples x `decode_ms_per_sample`, divided over `decode_threads` |
        | copy to the GPU | bytes at `h2d_gbps` |
        | train | `step_ms` |

        Without `decode_ms_per_sample`, decoding is estimated only for video, from a calibration of
        the GPU's decoder, and left out for other data. Audio uses `decode_ms_per_audio_second`
        instead. Patches count only the chunks that have to be decompressed. Data that a decoded
        pool already holds costs nothing.

        Args:
            latency_ms: The time to the first byte of a request. The default is 25 for object
                storage and 0.1 for local files.
            bandwidth_gbps: The read bandwidth, in GB/s. The default is 1 for object storage and 3
                for local files.
            concurrency: The number of requests in flight. The default is 64 for object storage and
                16 for local files.
            decode_ms_per_sample: The time one thread takes to decode a sample.
            decode_threads: The number of decode threads.
            step_ms: The time of a training step, such as `pipe.ceiling(train_step)["step_ms"]`
                ([`Pipeline.ceiling`][forebay.Pipeline.ceiling]). `None` uses the view's `ceiling`
                when one is set, else 0.
            decode_ms_per_audio_second: The time one thread takes to decode a second of audio.
            h2d_gbps: The bandwidth from host to GPU, in GB/s. `None` uses this machine's
                calibration, or 12.

        Returns:
            The estimate. `samples_per_s` is the overall rate, and `binding` names the stage that
            limits it.

        Raises:
            ValueError: A video view was planned without `resolve=True`, and `decode_ms_per_sample`
                is not given."""
        remote = "://" in self.dataset_dir
        lat = latency_ms if latency_ms is not None else (25.0 if remote else 0.1)
        bw = (bandwidth_gbps if bandwidth_gbps is not None else (1.0 if remote else 3.0)) * 1e9
        conc = concurrency or (64 if remote else 16)
        st = self.steps
        nvdec_src: str | None = None
        io = st["gets"] / conc * lat + st["fetched"] / bw * 1e3
        if self.kind is ViewKind.VIDEO and not self.resolved and decode_ms_per_sample is None:
            raise ValueError(
                "video estimates need plan_view(resolve=True) (requests and decode work)"
            )
        if decode_ms_per_sample is not None:
            dec = st["samples"] * decode_ms_per_sample / decode_threads
            # Patches: decompression scales with chunks.
            if "chunks" in st and "pool_hits" in st:
                dec = dec * (st["chunks"] - st["pool_hits"]) / np.maximum(st["chunks"], 1)
            elif "pool_hits" in st and self.kind is ViewKind.IMAGE:
                # Images: pool hits are not decoded.
                dec = dec * (st["samples"] - st["pool_hits"]) / np.maximum(st["samples"], 1)
        elif self.kind is ViewKind.VIDEO:
            pp, ref_px, fps, nvdec_src = _nvdec()
            dec = (st["decoded"] * pp + st["decoded_px"]) / ((pp + ref_px) * fps) * 1e3
        elif self.kind is ViewKind.AUDIO and decode_ms_per_audio_second is not None:
            # Whole files of the decoded-pool misses (the lane decodes a file whole, then cuts).
            secs = st["decoded_seconds"] if "decoded_seconds" in st else st["audio_seconds"]
            dec = secs * decode_ms_per_audio_second / decode_threads
        else:
            dec = np.zeros_like(io)
        if self.kind is ViewKind.TENSOR:
            h2d = st["bytes"] / ((h2d_gbps or _h2d_gbps()) * 1e9) * 1e3
        else:
            h2d = np.zeros_like(io)
        train = (
            step_ms if step_ms is not None else (self.ceiling["step_ms"] if self.ceiling else None)
        )
        tr = np.full_like(io, train if train is not None else 0.0)
        bound = np.maximum(np.maximum(np.maximum(io, dec), tr), h2d)
        samples = float(st["samples"].sum())

        def rate(ms: NDArray) -> float:
            t = float(np.sum(ms))
            return samples / (t / 1e3) if t > 0 else math.inf

        stages = {"io": rate(io), "decode": rate(dec), "train": rate(tr), "h2d": rate(h2d)}
        binding = min(stages, key=lambda k: stages[k])
        return {
            "io_ms": io,
            "decode_ms": dec,
            "h2d_ms": h2d,
            "bound_ms": bound,
            "samples_per_s": stages[binding],
            "stage_samples_per_s": stages,
            "binding": binding,
            "model": {
                "nvdec": nvdec_src
                if self.kind is ViewKind.VIDEO and decode_ms_per_sample is None
                else None,
                "latency_ms": lat,
                "bandwidth_gbps": bw / 1e9,
                "concurrency": conc,
                "decode_ms_per_sample": decode_ms_per_sample,
                "decode_threads": decode_threads,
                "step_ms": train,
            },
        }


def _nvdec() -> tuple[float, float, float, str]:
    """Return (fixed per-picture cost in pixels, reference pixels, reference frames/s, source).

    Per-frame NVDEC time at px is (fixed + px) / (fixed + ref_px) / ref_fps. The reference is your
    videos' rate when calibrated with --video (bitrate matters, not only pixels), else the
    synthetic 720p clips, else the RTX 2060 SUPER defaults."""
    try:
        from forebay import _calibrate as calibrate

        c = calibrate.load()
    except Exception:
        c = None
    pp = (c or {}).get("picture_px") or PICTURE_PX
    if c and c.get("nvdec_files"):
        f = c["nvdec_files"]
        return pp, f["px"], f["fps"], f"calibrated on {f['files']} of your videos"
    if c and c.get("nvdec_fps_720p"):
        return (
            pp,
            1280 * 720,
            c["nvdec_fps_720p"],
            "calibrated on synthetic 720p (calibrate --video for yours)",
        )
    return pp, 1280 * 720, NVDEC_FPS_720P, "defaults (RTX 2060 SUPER, synthetic 720p)"


def _flatten(out: dict[str, Any], prefix: str, d: Mapping[str, Any]) -> None:
    """Add `d`'s values to `out` as `prefix_key` (nested: `prefix_key_sub`; lists as text)."""
    for k, v in d.items():
        if isinstance(v, Mapping):
            _flatten(out, f"{prefix}_{k}", v)
        else:
            out[f"{prefix}_{k}"] = v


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
        from forebay import _calibrate as calibrate

        c = calibrate.load()
    except Exception:
        c = None
    return (c or {}).get("h2d_gbps") or 12.0
