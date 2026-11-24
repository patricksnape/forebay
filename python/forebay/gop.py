"""GOP selection for video bakes: pick the keyframe interval from how a pipeline reads its clips.

    spec = fb.Video(gop="auto", pipeline=pipe)          # or gop=0.5 (seconds), short_side=320
    report = fb.choose_gop(pipe, spec)                    # the table, without baking
    fb.bake(src, out, transcode={"media": spec})          # re-encodes media, rebuilds media_index

Short GOPs cut decode (a random clip start decodes from the keyframe before it; clips spanning
several groups decode each from its keyframe) but cost bytes (more intra frames). The trade-off
depends on the clips (frames, stride / fps / spread, align) and on the encoder, so it is measured,
not modelled: `sample` videos of the dataset are re-encoded at every candidate GOP with the bake's
settings, and the pipeline's own planner (plan_view(resolve=True), exact decoded counts from the
media: B-frames it skips included) plans `steps` of the same clips over each. The choice: the
cheapest decode (frames x (fixed + pixels): NVDEC cost) whose bytes stay within `budget` x the
smallest re-encode's; ties go to the longer GOP.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Video:
    """A video transcode for fb.bake: H.264 (libx264 `preset`, `crf`), a keyframe every `gop`
    seconds ("auto": choose_gop for `pipeline`, default the bake's order pipeline), short side
    `short_side` (None: kept)."""

    gop: float | str = "auto"
    short_side: int | None = None
    crf: int = 20
    preset: str = "veryfast"
    #: "x264" (CPU) or "nvenc" (GPU encoder; crf is its constant-quality level).
    encoder: str = "x264"
    candidates: tuple = (0.25, 0.5, 1.0, 2.0, 4.0)
    budget: float = 1.3
    sample: int = 24
    steps: int = 100
    pipeline: object = None
    workers: int = 4


@dataclass
class GopReport:
    rows: list  # per candidate: gop (s; None = the source as is), bytes_per_s, decoded, frames, cost_ms, ...
    chosen: float
    budget: float
    sampled_videos: int
    clips: int
    notes: list = field(default_factory=list)

    def text(self) -> str:
        lines = [f"GOP selection: {self.sampled_videos} videos re-encoded per candidate, {self.clips} planned clips each"]
        best = min(r["bytes_per_s"] for r in self.rows if r["gop"] is not None)
        lines.append("  gop      bytes/s   x smallest  decoded/clip  decoded/shown  NVDEC ms/clip")
        for r in self.rows:
            g = "source" if r["gop"] is None else f"{r['gop']:g} s"
            mark = "  <- chosen" if r["gop"] == self.chosen else ""
            lines.append(f"  {g:<7} {r['bytes_per_s'] / 1e3:8.0f} kB {r['bytes_per_s'] / best:8.2f}x {r['decoded']:12.1f} "
                         f"{r['decoded'] / max(r['frames'], 1):13.2f} {r['cost_ms']:13.2f}{mark}")
        lines.append(f"  chosen: the cheapest decode within {self.budget:g}x the smallest re-encode's bytes")
        return "\n".join(lines + [f"  note: {n}" for n in self.notes])


def _sample_pipe(pipe, uri):
    """`pipe`'s clip sampling over another dataset (the sample): per-dataset parts dropped."""
    import forebay as fb

    plan = pipe.plan
    units = plan.units if isinstance(plan.units, fb.Segments) else None
    p2 = fb.Plan(fb.Dataset(uri), batch=plan.batch, seed=plan.seed, units=units)
    vd = replace(pipe._video, manifest=None, sample_buckets=None, buckets=None,
                 crop=None if not isinstance(pipe._video.crop, tuple) else pipe._video.crop)
    if isinstance(vd.size, list):
        vd = replace(vd, size=vd.size[0])
    return replace(pipe, plan=p2, _video=vd, _maps=())


def _pick_rows(n, sample, among=None):
    """Rows spread over the dataset, or over `among` (the rows a bake writes; deterministic)."""
    pool = np.arange(n) if among is None else np.sort(np.asarray(list(among), np.int64))
    k = min(sample, len(pool))
    return sorted(set(pool[np.linspace(0, len(pool) - 1, k).round().astype(int)].tolist()))


def _extract(src_uri, objs, rows_tbl, col, rows, endpoint, tmp):
    from forebay.bake import _obj_uri
    from forebay.tools import _manifest as M

    o = np.asarray(rows_tbl.column(f"{col}.object"))
    off = np.asarray(rows_tbl.column(f"{col}.offset"))
    ln = np.asarray(rows_tbl.column(f"{col}.len"))
    paths = []
    for r in rows:
        p = os.path.join(tmp, f"src{r}.mp4")
        with M.open_ranged(_obj_uri(src_uri, objs[int(o[r])]), endpoint) as f:
            f.seek(int(off[r]))
            data = f.read(int(ln[r]))
        with open(p, "wb") as g:
            g.write(data)
        paths.append(p)
    return paths


def _write_sample(out, paths, workers):
    """A small video Lance dataset (the ingest_lance layout) of `paths`, with its manifest."""
    import lance
    import pyarrow as pa

    from forebay.tools import ingest_lance as IL

    sch = IL.schema()
    rows = []
    import concurrent.futures as cf

    import forebay._forebay as fbn

    def one(ip):
        i, p = ip
        index, st = fbn.ingest(p)
        with open(p, "rb") as f:
            media = f.read()
        st["audio_transcoded"] = False
        return (i, p, media, index, st, -1, None)

    with cf.ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(one, enumerate(paths)))
    from lance.blob import blob_array

    lance.write_dataset(pa.RecordBatchReader.from_batches(sch, [IL._batch(rows, sch, blob_array)]), out, schema=sch,
                        mode="overwrite")
    return sum(len(r[2]) for r in rows), sum(r[4].get("duration_s") or 0 for r in rows)


def choose_gop(pipe, spec: Video | None = None, src=None, tmpdir: str | None = None, manifest_bin: str | None = None,
               endpoint: str | None = None, rows=None) -> GopReport:
    """Measure each candidate GOP on a sample of `pipe`'s dataset (of `rows` when given: a bake
    measures on the rows it writes). See the module doc."""
    import concurrent.futures as cf

    import forebay as fb
    from forebay.plan_view import NVDEC_FPS_720P, PICTURE_PX
    from forebay.tools import ingest_lance as IL
    from forebay.tools.union import _objects_at, _read_manifest

    spec = spec or Video()
    if pipe._video is None:
        raise ValueError("choose_gop: a video pipeline (.video(...))")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("choose_gop needs ffmpeg")
    src_uri = src or pipe.plan.source.uri
    endpoint = endpoint or getattr(pipe.plan.source, "endpoint", None)
    rows_tbl, objs, meta = _read_manifest(src_uri, endpoint)
    objs = _objects_at(objs, meta["dataset_uri"], src_uri)
    col = "media" if "media" in meta["blob_columns"] else meta["blob_columns"][0]
    rows = _pick_rows(rows_tbl.num_rows, spec.sample, rows)
    tmp = tempfile.mkdtemp(prefix="forebay-gop-", dir=tmpdir)
    exe = manifest_bin or shutil.which("forebay-manifest")
    try:
        srcs = _extract(src_uri, objs, rows_tbl, col, rows, endpoint, tmp)
        out = []
        cands = ([None] if spec.short_side is None else []) + list(spec.candidates)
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
                                                                spec.encoder),
                                zip(srcs, paths)))
            ds = os.path.join(d, "ds.lance")
            nbytes, secs = _write_sample(ds, paths, spec.workers)
            if exe is None:
                raise RuntimeError("choose_gop needs forebay-manifest (manifest_bin= or on PATH)")
            IL.build_manifest(ds, manifest_bin=exe, quiet=True)
            v = _sample_pipe(pipe, ds).plan_view(steps=spec.steps, resolve=True, media_sample=1 << 20)
            s = v.samples
            ok = s["ok"]
            clips = int(ok.sum())
            dec = s["decoded"][ok].astype(float)
            px = (s["width"][ok].astype(float) * s["height"][ok].astype(float))
            out.append(dict(gop=g, bytes_per_s=nbytes / max(secs, 1e-9), decoded=dec.mean(),
                            frames=s["frames"][ok].mean(), io_bytes=s["bytes"][ok].mean(),
                            cost_ms=float(((dec * (px + PICTURE_PX)).mean()) / unit * 1e3)))
            for p in ([] if g is None else paths):
                os.unlink(p)
        enc = [r for r in out if r["gop"] is not None]
        best = min(r["bytes_per_s"] for r in enc)
        ok_rows = [r for r in enc if r["bytes_per_s"] <= spec.budget * best] or [min(enc, key=lambda r: r["bytes_per_s"])]
        chosen = min(ok_rows, key=lambda r: (round(r["cost_ms"], 3), -r["gop"]))["gop"]
        notes = []
        if pipe._video.align == "keyframe":
            notes.append("align='keyframe': clips start on keyframes, so a longer GOP also means fewer distinct starts "
                         f"(~{10 / chosen:.0f} per 10 s at {chosen:g} s)")
        return GopReport(out, chosen, spec.budget, len(rows), clips, notes)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
