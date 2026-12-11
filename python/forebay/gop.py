"""GOP selection for video primes: pick the keyframe interval from how a pipeline reads its clips.

    spec = forebay.gop.Video(gop=forebay.options.Gop.AUTO, pipeline=pipe)          # or gop=0.5 (seconds), short_side=320
    report = forebay.gop.choose_gop(pipe, spec)                    # the table, without priming
    forebay.prime(src, out, transcode={"media": spec})          # re-encodes media, rebuilds media_index

Short GOPs cut decode (a random clip start decodes from the keyframe before it; clips spanning
several groups decode each from its keyframe) but cost bytes (more intra frames). The trade-off
depends on the clips (frames, stride / fps / spread, align) and on the encoder, so it is measured,
not modelled: `sample` videos of the dataset are re-encoded at every candidate GOP with the primed dataset's
settings, and the pipeline's own planner (plan_view(resolve=True), exact decoded counts from the
media: B-frames it skips included) plans `steps` of the same clips over each. The choice: the
cheapest decode (frames x (fixed + pixels): NVDEC cost) whose bytes stay within `budget` x the
smallest re-encode's; ties go to the longer GOP.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, TypedDict, overload

import numpy as np

from forebay._typing import NDArray
from forebay.options import Align, Encoder, Gop, X264Preset, check_option

if TYPE_CHECKING:

    from forebay._table import Table

    from forebay import Pipeline, Segments, UnitTable, _Video


@dataclass(frozen=True)
class Video:
    """Re-encode a video column as H.264 with a fixed keyframe interval, for [`forebay.prime`][forebay.prime].

    The keyframe interval, or GOP, trades decode work for bytes. A clip that starts at a random time is decoded
    from the keyframe before its start, so a shorter GOP wastes fewer decoded frames, but its extra intra frames
    make the files larger. [`choose_gop`][forebay.gop.choose_gop] measures that trade for a pipeline's clips.

    ```python
    spec = forebay.gop.Video(gop=forebay.options.Gop.AUTO, pipeline=pipe)    # or gop=0.5 (seconds), short_side=320
    forebay.prime(src, out, transcode={"media": spec})           # re-encodes media, rebuilds its media index
    ```

    Args:
        gop: The keyframe interval. One of:

            - a number of seconds;
            - `forebay.options.Gop.AUTO`, one interval for the dataset, chosen by `choose_gop` for `pipeline`;
            - `forebay.options.Gop.PER_VIDEO`, one interval per video, chosen by `choose_per_video` within the same byte
              budget;
            - `{source row: seconds}`, an interval for each video;
            - `None`, the encoder's own keyframe placement.
        short_side: The encode's short side, at most this many pixels. A smaller video is not scaled up.
            `None` keeps the source size.
        crf: The constant rate factor; lower is better quality. With NVENC, its constant-quality level.
        preset: The libx264 speed and size preset, a `forebay.options.X264Preset`.
        encoder: `forebay.options.Encoder.X264` encodes on the CPU; `forebay.options.Encoder.NVENC` encodes in-process on an
            NVIDIA GPU.
        ffmpeg: The ffmpeg program that runs `forebay.options.Encoder.X264`. libx264 is GPL-licensed, so Forebay never
            links it and runs the encode in this program instead. NVENC needs no ffmpeg program.
        candidates: The intervals, in seconds, that `forebay.options.Gop.AUTO` and `PER_VIDEO` choose among.
        budget: The bytes the chosen interval may cost, as a multiple of the smallest candidate re-encode. With
            `PER_VIDEO`, a multiple of the longest interval's re-encode.
        sample: The number of videos re-encoded at every candidate interval to measure them.
        steps: The pipeline steps planned over each candidate to count decoded frames.
        min_starts_per_s: The fewest keyframes per second a candidate may give, measured on the encoded sample.
            This matters for pipelines with `align=forebay.Align.KEYFRAME`, whose clips start only on keyframes,
            so the interval also limits how many distinct starts there are. `None` means 1.0 for keyframe-aligned
            pipelines and no limit otherwise.
        pipeline: The pipeline whose clips the interval is chosen for. `None` uses the primed dataset's `order`
            pipeline.
        workers: The encode threads.

    Raises:
        TypeError: `encoder`, `preset` or `gop` has the wrong type, for example a string.
    """

    gop: "float | Gop | dict[int, float] | None" = Gop.AUTO
    short_side: int | None = None
    crf: int = 20
    preset: X264Preset = X264Preset.VERYFAST
    encoder: Encoder = Encoder.X264
    ffmpeg: str = "ffmpeg"
    candidates: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
    budget: float = 1.3
    sample: int = 24
    steps: int = 100
    min_starts_per_s: float | None = None
    pipeline: "Pipeline | None" = None
    workers: int = 4

    def __post_init__(self) -> None:
        object.__setattr__(self, "encoder", Encoder.of(self.encoder, "forebay.gop.Video(encoder=)"))
        X264Preset.of(self.preset, "forebay.gop.Video(preset=)")
        check_option(self.gop, (Gop, int, float, dict, type(None)), "forebay.gop.Video(gop=)")


def _need_ffmpeg(spec: Video, what: str) -> None:
    if spec.encoder is Encoder.X264 and shutil.which(spec.ffmpeg) is None:
        raise RuntimeError(f"{what} with forebay.options.Encoder.X264 need the ffmpeg program ({spec.ffmpeg!r} not found); "
                           "forebay.options.Encoder.NVENC needs none")


class GopRow(TypedDict):
    """One candidate GOP's measurements (`GopReport.rows`).

    Attributes:
        gop: Keyframe interval in seconds; `None` = the source as is.
        bytes_per_s: Encoded bytes per second of video.
        decoded: Frames decoded per clip.
        starts_per_s: Keyframes per second.
        frames: Frames shown per clip.
        io_bytes: Bytes read per clip.
        cost_ms: NVDEC milliseconds per clip.
    """

    gop: float | None
    bytes_per_s: float
    decoded: float
    starts_per_s: float
    frames: float
    io_bytes: float
    cost_ms: float


@dataclass
class GopReport:
    """The result of `choose_gop`: every candidate GOP's measurements and the chosen one.

    Args:
        rows: One `GopRow` per candidate.
        chosen: The chosen GOP in seconds: the cheapest decode within `budget` x the smallest
            re-encode's bytes (ties go to the longer GOP).
        budget: The byte budget used, as a multiple of the smallest re-encode.
        sampled_videos: Videos re-encoded per candidate.
        clips: Planned clips measured per candidate.
        notes: Remarks, such as the start-point variety constraint.
    """
    rows: list[GopRow]
    chosen: float
    budget: float
    sampled_videos: int
    clips: int
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        """Return the table of candidates (bytes, decode work, NVDEC cost, keyframes) with the chosen one marked."""
        lines = [f"GOP selection: {self.sampled_videos} videos re-encoded per candidate, {self.clips} planned clips each"]
        best = min(r["bytes_per_s"] for r in self.rows if r["gop"] is not None)
        lines.append("  gop      bytes/s   x smallest  decoded/clip  decoded/shown  NVDEC ms/clip  starts/s")
        for r in self.rows:
            g = "source" if r["gop"] is None else f"{r['gop']:g} s"
            mark = "  <- chosen" if r["gop"] == self.chosen else ""
            lines.append(f"  {g:<7} {r['bytes_per_s'] / 1e3:8.0f} kB {r['bytes_per_s'] / best:8.2f}x {r['decoded']:12.1f} "
                         f"{r['decoded'] / max(r['frames'], 1):13.2f} {r['cost_ms']:13.2f} {r.get('starts_per_s', 0):9.2f}{mark}")
        lines.append(f"  chosen: the cheapest decode within {self.budget:g}x the smallest re-encode's bytes")
        return "\n".join(lines + [f"  note: {n}" for n in self.notes])


def _sample_pipe(pipe: "Pipeline", uri: str, rows: Sequence[int] | None = None,
                 column: str | None = None) -> "Pipeline":
    """Return `pipe`'s clip sampling over another dataset (the sample; its row i is source row rows[i]).

    Segments are kept, a UnitTable's units of the sampled videos remapped, other per-dataset parts
    dropped."""
    import forebay

    plan = pipe.plan
    assert pipe._video is not None
    units: Segments | UnitTable | None = plan.units if isinstance(plan.units, forebay.Segments) else None
    if isinstance(plan.units, forebay.UnitTable) and rows is not None:
        at = {int(r): i for i, r in enumerate(rows)}
        ut = plan.units
        keep = [k for k, v in enumerate(ut.video) if int(v) in at]
        if keep:
            units = forebay.UnitTable(video=tuple(at[int(ut.video[k])] for k in keep), start=tuple(ut.start[k] for k in keep),
                                 end=tuple(ut.end[k] for k in keep),
                                 box=None if ut.box is None else tuple(ut.box[k] for k in keep))
    p2 = forebay.Plan(forebay.Dataset(uri), global_batch_size=plan.global_batch_size, seed=plan.seed, units=units)
    src = _video_spec(pipe, column)
    # (the sample's column: ingest_video layout; the decode is what is measured: per-video boxes and buckets, which
    # are keyed by the source's rows, and the tensor columns, which the sample does not have, are dropped)
    per_video = (src.crop is not None and not isinstance(src.crop, forebay.VideoCrop)
                 and not isinstance(src.crop[0], (int, float)))
    vd = replace(src, column="media", manifest=None, sample_buckets=None, buckets=None, feats=(),
                 crop=None if per_video or not isinstance(src.crop, tuple) else src.crop)
    return replace(pipe, plan=p2, _video=vd, _more_videos=(), _maps=())


def _video_spec(pipe: "Pipeline", column: str | None) -> "_Video":
    """Return the `.video()` spec of `pipe` that reads `column` (`None`: the first video column).

    Raises:
        ValueError: `pipe` has no video lane over `column`."""
    specs = ((pipe._video,) if pipe._video is not None else ()) + pipe._more_videos
    for v in specs:
        if column is None or v.column == column:
            return v
    raise ValueError(f"the pipeline has no .video(column={column!r}) (has {[v.column for v in specs]})")


def _pick_rows(n: int, sample: int, among: Iterable[int] | None = None) -> list[int]:
    """Rows spread over the dataset, or over `among` (the rows a primed dataset writes; deterministic)."""
    pool = np.arange(n) if among is None else np.sort(np.asarray(list(among), np.int64))
    k = min(sample, len(pool))
    return sorted(set(pool[np.linspace(0, len(pool) - 1, k).round().astype(int)].tolist()))


def _extract(src_uri: str, objs: Sequence[str], rows_tbl: "Table", col: str, rows: Sequence[int], endpoint: str | None,
             tmp: str) -> list[str]:
    from forebay.priming import _obj_uri
    from forebay.tools import _manifest as M

    o = np.asarray(rows_tbl[f"{col}.object"])
    off = np.asarray(rows_tbl[f"{col}.offset"])
    ln = np.asarray(rows_tbl[f"{col}.len"])
    paths: list[str] = []
    for r in rows:
        p = os.path.join(tmp, f"src{r}.mp4")
        with M.open_ranged(_obj_uri(src_uri, objs[int(o[r])]), endpoint) as f:
            f.seek(int(off[r]))
            data = f.read(int(ln[r]))
        with open(p, "wb") as g:
            g.write(data)
        paths.append(p)
    return paths


_LAST_KEYFRAMES = 0  # (keyframes of the last _write_sample call)


def _gop_of(r: GopRow) -> float:
    g = r["gop"]
    assert g is not None  # (a re-encoded candidate)
    return g


@overload
def _write_sample(out: str, paths: Sequence[str], workers: int, per_row: Literal[False] = False) -> tuple[int, float]: ...


@overload
def _write_sample(out: str, paths: Sequence[str], workers: int, per_row: Literal[True]) -> tuple[list[int], list[float]]: ...


def _write_sample(out: str, paths: Sequence[str], workers: int,
                  per_row: bool = False) -> tuple[int, float] | tuple[list[int], list[float]]:
    """Write a video dataset (the ingest_video layout, `forebay.writer`) of `paths` (row i = paths[i]) in chunks.

    Returns (total bytes, total seconds), or per_row: ([bytes], [seconds])."""
    import concurrent.futures as cf

    import forebay._forebay as fbn
    from forebay import writer
    from forebay.tools import ingest_video as IL

    sch = IL.schema()
    sizes: list[int] = []
    secs: list[float] = []
    keys: list[int] = []

    def one(ip: tuple[int, str]) -> tuple[int, str, bytes, bytes, dict[str, str | int | float | bool | list[float]], int, None]:
        i, p = ip
        index, st = fbn.ingest(p)
        with open(p, "rb") as f:
            media = f.read()
        st["audio_transcoded"] = False
        return (i, p, media, index, st, -1, None)

    def batches() -> Iterator[dict[str, Any]]:
        with cf.ThreadPoolExecutor(workers) as ex:
            for c in range(0, len(paths), 32):
                rows = list(ex.map(one, [(i, paths[i]) for i in range(c, min(c + 32, len(paths)))]))
                for r in rows:
                    sizes.append(len(r[2]))
                    duration = r[4].get("duration_s") or 0.0
                    assert isinstance(duration, (int, float))
                    secs.append(duration)
                    kf = r[4].get("keyframe_times") or []
                    assert isinstance(kf, list)
                    keys.append(len(kf))
                yield IL._batch(rows)

    writer.write(out, sch, batches(), overwrite=True, builder="forebay.gop.choose_gop")
    global _LAST_KEYFRAMES
    _LAST_KEYFRAMES = sum(keys)  # (last call's keyframe count: the start-point check)
    return (sizes, secs) if per_row else (sum(sizes), sum(secs))


def choose_gop(pipe: "Pipeline", spec: Video | None = None, src: str | None = None, tmpdir: str | None = None,
               endpoint: str | None = None,
               rows: Iterable[int] | None = None, column: str | None = None) -> GopReport:
    """Measure each candidate keyframe interval on a sample of the dataset, and choose one for `pipe`.

    A shorter interval, or GOP, means less decoding: a clip that starts at a random time is decoded from the
    keyframe before its start, and a clip that spans several groups decodes each from its keyframe. It also
    means more intra frames, and so more bytes. The balance depends on the clips (their frames, stride, frame
    rate, spread and alignment) and on the encoder, so Forebay measures it instead of modelling it.

    `spec.sample` videos are re-encoded at every candidate interval with the prime's settings. The pipeline's
    own planner then plans `spec.steps` of the same clips over each re-encode with `plan_view(resolve=True)`,
    which counts the decoded frames exactly from the media, including the B-frames the lane skips. The choice is
    the interval with the cheapest decode, costed as NVDEC costs it (frames multiplied by a fixed cost plus the
    pixels), among those whose bytes stay within `spec.budget` times the smallest re-encode. A tie goes to the
    longer interval.

    ```python
    report = forebay.gop.choose_gop(pipe, forebay.gop.Video(gop=forebay.options.Gop.AUTO, pipeline=pipe))   # the table, without priming
    print(report.text())
    ```

    Args:
        pipe: A pipeline with a video lane.
        spec: The transcode whose candidates, budget and encoder to measure. `None` means `Video()`.
        src: The dataset to sample. `None` means `pipe`'s source.
        tmpdir: The scratch directory for the re-encodes. `None` means the system's temporary directory.
        endpoint: The object-store endpoint. `None` means the source's.
        rows: The dataset rows to sample from; a prime passes the rows it writes. `None` means every row.
        column: The video column to measure, one of the pipeline's `.video(column=)`. `None` means the first.

    Returns:
        A `GopReport`, whose `chosen` is the chosen interval in seconds.

    Raises:
        ValueError: `pipe` has no video lane.
        RuntimeError: The encoder is x264 and `spec.ffmpeg` is not available.
    """
    import concurrent.futures as cf

    from forebay.plan_view import NVDEC_FPS_720P, PICTURE_PX
    from forebay.tools import ingest_video as IL
    from forebay.tools.union import _objects_at, _read_manifest

    spec = spec or Video()
    if pipe._video is None:
        raise ValueError("choose_gop: a video pipeline (.video(...))")
    _need_ffmpeg(spec, "choose_gop")
    src_uri = src or pipe.plan.source.uri
    endpoint = endpoint or getattr(pipe.plan.source, "endpoint", None)
    rows_tbl, objs, meta = _read_manifest(src_uri, endpoint)
    objs = _objects_at(objs, meta["dataset_uri"], src_uri)
    col = _video_spec(pipe, column).column
    picked = _pick_rows(rows_tbl.num_rows, spec.sample, rows)
    tmp = tempfile.mkdtemp(prefix="forebay-gop-", dir=tmpdir)
    try:
        srcs = _extract(src_uri, objs, rows_tbl, col, picked, endpoint, tmp)
        out: list[GopRow] = []
        cands: list[float | None] = ([None] if spec.short_side is None else []) + list(spec.candidates)
        unit = (1280 * 720 + PICTURE_PX) * NVDEC_FPS_720P  # equivalent pixels NVDEC decodes per second
        clips = 0
        for g in cands:
            d = os.path.join(tmp, "src" if g is None else f"g{g:g}")
            os.makedirs(d)
            if g is None:
                paths = srcs
            else:
                paths = [os.path.join(d, os.path.basename(p)) for p in srcs]
                with cf.ThreadPoolExecutor(spec.workers) as ex:
                    list(ex.map(lambda ab: IL.encode_video(ab[0], ab[1], g, spec.short_side, spec.crf, spec.preset,
                                                                spec.encoder, spec.ffmpeg),
                                zip(srcs, paths)))
            ds = os.path.join(d, "ds")
            nbytes, secs = _write_sample(ds, paths, spec.workers)
            v = _sample_pipe(pipe, ds, picked, col).plan_view(steps=spec.steps, resolve=True, media_sample=1 << 20)
            s = v.samples
            ok = s["ok"]
            clips = int(ok.sum())
            dec = s["decoded"][ok].astype(float)
            px = (s["width"][ok].astype(float) * s["height"][ok].astype(float))
            out.append(GopRow(gop=g, bytes_per_s=nbytes / max(secs, 1e-9), decoded=dec.mean(),
                              starts_per_s=_LAST_KEYFRAMES / max(secs, 1e-9),
                            frames=s["frames"][ok].mean(), io_bytes=s["bytes"][ok].mean(),
                            cost_ms=float(((dec * (px + PICTURE_PX)).mean()) / unit * 1e3)))
            for p in ([] if g is None else paths):
                os.unlink(p)
        enc = [r for r in out if r["gop"] is not None]
        min_starts = spec.min_starts_per_s
        if min_starts is None and pipe._video.align is Align.KEYFRAME:
            min_starts = 1.0
        if min_starts is not None:
            # (10% slack: keyframe counts over clip durations land just under 1 / GOP, e.g. 10 in 10.03 s.)
            varied = [r for r in enc if r["starts_per_s"] >= 0.9 * min_starts]
            enc = varied or [max(enc, key=lambda r: r["starts_per_s"])]
        best = min(r["bytes_per_s"] for r in enc)
        ok_rows = [r for r in enc if r["bytes_per_s"] <= spec.budget * best] or [min(enc, key=lambda r: r["bytes_per_s"])]
        chosen = _gop_of(min(ok_rows, key=lambda r: (round(r["cost_ms"], 3), -_gop_of(r))))
        notes: list[str] = []
        if min_starts is not None:
            got = next(r["starts_per_s"] for r in out if r["gop"] == chosen)
            notes.append(f"start-point variety: candidates with >= {min_starts:g} keyframes per second (clips start "
                         f"on keyframes); chosen {got:.2f} /s")
        return GopReport(out, chosen, spec.budget, len(picked), clips, notes)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@dataclass
class PerVideoReport:
    """The result of choosing one GOP per video (`forebay.options.Gop.PER_VIDEO`).

    Args:
        gops: Source row to its chosen GOP in seconds.
        budget: The byte budget used, as a multiple of the bytes at the longest GOP.
        predicted: Totals, with cost in NVDEC ms per epoch: `"per_video"` `(bytes, cost)`, `"uniform"`
            (the best single GOP) `(gop, bytes, cost)`, and `"per_video_same_bytes"` `(bytes, cost)`
            (per-video at the uniform GOP's bytes).
        counts: GOP in seconds to the number of videos using it.
        curves: Source row to `(a, k, d_lo, d_hi, uses)`: bytes `a + k / g` at GOP `g`, decode cost per
            clip at the shortest and longest probe, and the expected clips per epoch.
        notes: Remarks.
    """
    gops: dict[int, float]
    budget: float
    predicted: dict[str, tuple[float, ...]]
    counts: dict[float, int]
    curves: dict[int, tuple[float, float, float, float, float]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def chosen(self) -> dict[int, float]:
        """The chosen GOP per source row (`gops`)."""
        return self.gops

    def text(self) -> str:
        """Return the allocation, its predicted bytes and decode cost against the best single GOP."""
        pv, un = self.predicted["per_video"], self.predicted["uniform"]
        hist = ", ".join(f"{g:g} s: {n}" for g, n in sorted(self.counts.items()))
        return (f"per-video GOPs ({hist}) within {self.budget:g}x the longest-GOP bytes: predicted "
                f"{pv[0] / 1e6:.1f} MB, {pv[1] / 1e3:.2f} s NVDEC per epoch; best single GOP {un[0]:g} s: "
                f"{un[1] / 1e6:.1f} MB, {un[2] / 1e3:.2f} s; per-video at those bytes: "
                f"{self.predicted['per_video_same_bytes'][1] / 1e3:.2f} s "
                f"({100 * (1 - self.predicted['per_video_same_bytes'][1] / max(un[2], 1e-9)):.0f}% less decode)"
                + "".join(f"\n  note: {n}" for n in self.notes))


def _uses(pipe: "Pipeline", rows: Sequence[int], epochs: int = 4) -> dict[int, float]:
    """Expected clips per epoch of each source row under `pipe`'s plan (weights, units, where)."""
    a, b = pipe.epoch_bounds(0)
    r = pipe.plan_view(steps=(b - a) * epochs, start=a).samples["row"]
    c = np.bincount(r, minlength=max(rows) + 1 if len(rows) else 1) / epochs
    return {int(x): float(c[x]) for x in rows}


def _probe(pipe: "Pipeline", ds: str, n: int, clips_per_video: int, unit: float, picture_px: float,
           rows: Sequence[int] | None = None, column: str | None = None) -> tuple[NDArray, NDArray]:
    """Per probe-dataset row: mean NVDEC ms per clip of `pipe`'s clips over it (exact counts)."""
    p2 = _sample_pipe(pipe, ds, rows, column)
    steps = max(1, -(-n * clips_per_video // p2.plan.global_batch_size))
    s = p2.plan_view(steps=steps, resolve=True, media_sample=1 << 30).samples
    ok = s["ok"]
    cost = s["decoded"].astype(float) * (s["width"].astype(float) * s["height"].astype(float) + picture_px) / unit * 1e3
    tot = np.bincount(s["row"][ok], weights=cost[ok], minlength=n)
    cnt = np.bincount(s["row"][ok], minlength=n)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan), cnt


def choose_per_video(pipe: "Pipeline", spec: Video, src_uri: str, rows: Sequence[int], work: str,
                     endpoint: str | None = None,
                     clips_per_video: int = 6, column: str | None = None
                     ) -> tuple[PerVideoReport, dict[tuple[float, int], str]]:
    """Choose a keyframe interval for each video, minimising decode work within a byte budget.

    Every video is encoded twice, at the shortest and at the longest candidate interval. These probe encodes
    stay in `work`, so the prime can reuse them. The pipeline's planner measures each probe's decode work per
    clip exactly. Each video is then modelled from its two probes: its bytes as `a + k / g` for interval `g`,
    and its decode work as linear in `g`. On Kinetics-400 both models hold to about 1%.

    The intervals are allocated to minimise the total decode work, each video's weighted by its uses: the
    clips per epoch the plan expects from it, after weights and units. The constraint is that the total bytes
    stay within `spec.budget` times the total at the longest interval. A Lagrangian sweep over the candidates
    solves it.

    Args:
        pipe: A pipeline with a video lane.
        spec: The transcode, which gives the candidates, budget, encoder and workers.
        src_uri: The source dataset.
        rows: The source rows to choose intervals for.
        work: The scratch directory, where the probe encodes stay.
        endpoint: The object-store endpoint.
        clips_per_video: The clips planned per video to measure its decode work.
        column: The video column to measure, one of the pipeline's `.video(column=)`. `None` means the first.

    Returns:
        `(report, probes)`, where `report` is a `PerVideoReport` and `probes` maps `(interval, row)` to the path
        of the probe encode, for the prime to reuse.

    Raises:
        RuntimeError: The encoder is x264 and `spec.ffmpeg` is not available.
    """
    import concurrent.futures as cf

    from forebay.plan_view import NVDEC_FPS_720P, PICTURE_PX
    from forebay.tools import ingest_video as IL
    from forebay.tools.union import _objects_at, _read_manifest

    _need_ffmpeg(spec, "per-video GOPs")
    assert pipe._video is not None, "choose_per_video: a video pipeline (.video(...))"
    rows = [int(r) for r in rows]
    rows_tbl, objs, meta = _read_manifest(src_uri, endpoint)
    objs = _objects_at(objs, meta["dataset_uri"], src_uri)
    col = _video_spec(pipe, column).column
    cands = sorted(spec.candidates)
    min_starts = spec.min_starts_per_s
    if min_starts is None and pipe._video.align is Align.KEYFRAME:
        min_starts = 1.0
    if min_starts is not None:  # forced keyframes every g s: 1 / g starts per second
        cands = [g for g in cands if 1.0 / g >= min_starts] or [cands[0]]
    lo, hi = cands[0], cands[-1]
    srcs = _extract(src_uri, objs, rows_tbl, col, rows, endpoint, work)
    unit = (1280 * 720 + PICTURE_PX) * NVDEC_FPS_720P
    probes: dict[tuple[float, int], str] = {}
    meas: dict[float, tuple[NDArray, NDArray, NDArray]] = {}
    for g in (lo, hi):
        d = os.path.join(work, f"probe{g:g}")
        os.makedirs(d, exist_ok=True)
        paths = [os.path.join(d, f"{r}.mp4") for r in rows]
        with cf.ThreadPoolExecutor(spec.workers) as ex:
            list(ex.map(lambda ab: IL.encode_video(ab[0], ab[1], g, spec.short_side, spec.crf, spec.preset,
                                                   spec.encoder, spec.ffmpeg), zip(srcs, paths)))
        ds = os.path.join(d, "ds")
        sizes, _ = _write_sample(ds, paths, spec.workers, per_row=True)
        cost, cnt = _probe(pipe, ds, len(rows), clips_per_video, unit, PICTURE_PX, rows, col)
        meas[g] = (np.asarray(sizes, float), cost, cnt)
        probes.update({(g, r): p for r, p in zip(rows, paths)})
        shutil.rmtree(ds, ignore_errors=True)
    for p in srcs:
        os.unlink(p)
    uses = _uses(pipe, rows)
    b_lo, d_lo, _ = meas[lo]
    b_hi, d_hi, _ = meas[hi]
    fill = np.nanmean(d_hi / d_lo) if np.isfinite(d_hi / d_lo).any() else 1.0
    d_lo = np.where(np.isfinite(d_lo), d_lo, np.where(np.isfinite(d_hi), d_hi / fill, 0.0))
    d_hi = np.where(np.isfinite(d_hi), d_hi, d_lo * fill)
    k = np.maximum(b_lo - b_hi, 0.0) / (1 / lo - 1 / hi)
    a = b_hi - k / hi
    w = np.asarray([uses[r] for r in rows])
    G = np.asarray(cands)
    B = a[:, None] + k[:, None] / G[None]  # [video, candidate]
    D = w[:, None] * (d_lo[:, None] + (d_hi - d_lo)[:, None] * (G[None] - lo) / max(hi - lo, 1e-9))
    cap = spec.budget * B[:, -1].sum()

    def pick(lam: float) -> tuple[NDArray, float]:
        j = np.argmin(D + lam * B + 1e-12 * -G[None], axis=1)  # ties -> the longer GOP
        return j, B[np.arange(len(rows)), j].sum()

    def allocate(cap: float) -> NDArray:
        if pick(0.0)[1] <= cap:
            return pick(0.0)[0]
        lo_l, hi_l = 0.0, 1.0
        while pick(hi_l)[1] > cap and hi_l < 1e30:
            hi_l *= 4
        for _ in range(80):
            mid = (lo_l + hi_l) / 2
            lo_l, hi_l = (lo_l, mid) if pick(mid)[1] <= cap else (mid, hi_l)
        return pick(hi_l)[0]

    j = allocate(cap)
    gops = {r: float(G[i]) for r, i in zip(rows, j)}
    pv = (float(B[np.arange(len(rows)), j].sum()), float(D[np.arange(len(rows)), j].sum()))
    feas = [i for i in range(len(G)) if B[:, i].sum() <= cap] or [len(G) - 1]
    ub = min(feas, key=lambda i: (D[:, i].sum(), -G[i]))
    je = allocate(B[:, ub].sum())  # per-video at the single GOP's bytes: the like-for-like gain
    same = (float(B[np.arange(len(rows)), je].sum()), float(D[np.arange(len(rows)), je].sum()))
    counts: dict[float, int] = {}
    for g in gops.values():
        counts[g] = counts.get(g, 0) + 1
    rep = PerVideoReport(gops, spec.budget, {"per_video": pv, "uniform": (float(G[ub]), float(B[:, ub].sum()),
                                                                        float(D[:, ub].sum())),
                                              "per_video_same_bytes": same}, counts,
                         {r: (float(a[i]), float(k[i]), float(d_lo[i]), float(d_hi[i]), float(w[i]))
                          for i, r in enumerate(rows)})
    if pipe._video.align is Align.KEYFRAME:
        rep.notes.append("align=forebay.Align.KEYFRAME: longer GOPs also mean fewer distinct clip starts")
    for g in (lo, hi):  # probes the allocation does not use
        for r in rows:
            if gops[r] != g:
                os.unlink(probes.pop((g, r)))
    return rep, probes
