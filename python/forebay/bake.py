"""Bake a dataset view (any forebay manifest: Lance, indexed files / shards / records, unions) into a
Lance dataset laid out for how it is read.

    report = fb.bake("sintel-index/", "sintel-baked/", order="scene", transcode={"img1": "fbzc", "img2": "fbzc"})
    pipe = fb.Pipeline(fb.Plan(fb.Dataset("sintel-baked/"), ...)).image(column="img1", format="fbzc") ...

Layout: OUT/blobs.lance holds every unique blob once (a blob shared by rows, e.g. a Sintel frame
used by two pairs or one flow field used by the clean and final passes, is stored once), written in
the order rows are read (`order`: "storage", "plan" (a Pipeline's / Plan's epoch-0 order), an
attribute to group by (e.g. "scene"), or row indices), a row's columns next to each other, so one
range read brings a whole sample. OUT/_forebay is the logical manifest: the dataset's rows (in the
new order) pointing at those blobs, their scalar columns and kinds. Transcodes by kind
(`transcode` {column: "fbzc"}: PNG images -> FBZC, exact and GPU-decodable) update the kinds.
dry_run=True only returns the cost report (rows, unique blobs, bytes vs the source, duplication).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field, replace

import numpy as np

from forebay.tools import _manifest as M


@dataclass
class BakeReport:
    rows: int
    columns: list
    unique_blobs: int
    blob_refs: int
    source_bytes: int  # bytes the rows reference (with duplicates)
    unique_bytes: int  # bytes of unique blobs before transcodes
    out_bytes: int = 0  # bytes written (after transcodes)
    transcoded: dict = field(default_factory=dict)
    out: str | None = None
    gop: object = None  # forebay.gop.GopReport per video column ({column: report})

    def text(self) -> str:
        g = lambda b: f"{b / 2**30:.2f} GiB"  # noqa: E731
        s = (f"bake: {self.rows} rows x {self.columns}: {self.blob_refs} blob references -> {self.unique_blobs} unique "
             f"({self.blob_refs / max(self.unique_blobs, 1):.2f}x shared); referenced {g(self.source_bytes)}, unique "
             f"{g(self.unique_bytes)}")
        if self.out_bytes:
            s += f", written {g(self.out_bytes)} ({self.out_bytes / max(self.unique_bytes, 1):.2f}x of unique)"
        s += f"; transcoded {self.transcoded}" if self.transcoded else ""
        for c, g in (self.gop or {}).items():
            s += f"\n{c}: " + g.text()
        return s


def _order(src_uri, rows_tbl, order, n):
    if isinstance(order, (list, tuple, np.ndarray)):
        o = np.asarray(order, np.int64)
        if sorted(o.tolist()) != list(range(n)):
            raise ValueError("order: a permutation of the rows")
        return o
    if order == "storage":
        return np.arange(n)
    if order == "plan" or hasattr(order, "plan_view") or hasattr(order, "source"):
        raise ValueError('order="plan": pass the Pipeline (order=pipe) whose epoch-0 order to bake')
    if isinstance(order, str):
        col = rows_tbl.column(order).to_pylist()
        return np.asarray(sorted(range(n), key=lambda i: (str(col[i]), i)), np.int64)
    raise ValueError("order: 'storage', an attribute name, row indices, or a Pipeline")


def _plan_order(pipe, n):
    """Rows in the order a pipeline's epoch 0 reads them (first use), then the never-used ones."""
    a, b = pipe.epoch_bounds(0)
    view = pipe.plan_view(steps=b - a, start=a)
    seen, out = set(), []
    for r in view.samples["row"].tolist():
        if r not in seen:
            seen.add(r)
            out.append(r)
    out += [r for r in range(n) if r not in seen]
    return np.asarray(out, np.int64)


def _transcode(data: bytes, how: str) -> bytes:
    if how == "fbzc":
        import cv2

        from forebay import encode_blob

        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("fbzc transcode: not a decodable image")
        return encode_blob(np.ascontiguousarray(img[..., ::-1]), filter="rgb8")
    raise ValueError(f"transcode {how!r}: 'fbzc'")


def bake(src, out: str, order="storage", columns=None, transcode: dict | None = None, rows_per_file: int = 4096,
         dry_run: bool = False, endpoint: str | None = None, manifest_bin: str | None = None, rows=None,
         tmpdir: str | None = None) -> BakeReport:
    """Bake `src` (a dataset URI or fb.Dataset) into OUT (a local directory). See the module doc.
    rows: only these dataset rows (in `order`). transcode values: "fbzc" (images) or fb.Video(...)
    (videos: re-encoded with a chosen GOP; the column's `<column>_index` media index is rebuilt and
    the width / height / fps / duration_s scalars follow the new encode). tmpdir: scratch for
    video encodes (default: the system temp directory)."""
    import lance
    import pyarrow as pa
    from lance.blob import blob_array, blob_field

    from forebay.kinds import Kind, kinds as kinds_of
    from forebay.tools.union import _objects_at, _read_manifest

    src_uri = src if isinstance(src, str) else src.uri
    endpoint = endpoint or getattr(src, "endpoint", None)
    rows_tbl, objs, meta = _read_manifest(src_uri, endpoint)
    objs = _objects_at(objs, meta["dataset_uri"], src_uri)
    n = rows_tbl.num_rows
    cols = list(columns or meta["blob_columns"])
    transcode = dict(transcode or {})
    perm = _plan_order(order, n) if hasattr(order, "plan_view") else _order(src_uri, rows_tbl, order, n)
    if rows is not None:
        keep = set(int(r) for r in rows)
        perm = np.asarray([r for r in perm if int(r) in keep], np.int64)
    from forebay.gop import Video, choose_gop

    videos = {c: v for c, v in transcode.items() if isinstance(v, Video)}
    derived = {}  # index column -> its video column
    for c in videos:
        ic = f"{c}_index"
        if ic not in meta["blob_columns"]:
            raise ValueError(f"transcode {c}: a video column needs its media index column {ic}")
        derived[ic] = c
        if ic in cols:
            cols.remove(ic)
        cols.insert(cols.index(c) + 1, ic)
    gop_reports = {}
    for c, v in list(videos.items()):
        if v.gop == "auto":
            pipe = v.pipeline or (order if hasattr(order, "plan_view") else None)
            if pipe is None:
                raise ValueError(f"transcode {c}: fb.Video(gop='auto') needs pipeline= (or order=pipe)")
            gop_reports[c] = choose_gop(pipe, v, src=src_uri, tmpdir=tmpdir, manifest_bin=manifest_bin,
                                        endpoint=endpoint)
            videos[c] = v = replace(v, gop=gop_reports[c].chosen)
        transcode[c] = v
    n = len(perm)
    loc = {c: (np.asarray(rows_tbl.column(f"{c}.object")), np.asarray(rows_tbl.column(f"{c}.offset")),
               np.asarray(rows_tbl.column(f"{c}.len"))) for c in cols}
    # Unique blobs in first-use order (rows in the new order, a row's columns together).
    uid: dict = {}
    seq = []  # (column, object, offset, len, video uid for a derived index) per unique blob, in write order
    refs = {c: np.empty(n, np.int64) for c in cols}
    src_bytes = 0
    for new, r in enumerate(perm):
        for c in cols:
            o, off, ln = int(loc[c][0][r]), int(loc[c][1][r]), int(loc[c][2][r])
            src_bytes += ln
            if c in derived:  # rebuilt from its video's new encode
                vu = int(refs[derived[c]][new])
                key = ("index of", vu)
                if key not in uid:
                    uid[key] = len(seq)
                    seq.append((c, o, off, ln, vu))
                refs[c][new] = uid[key]
                continue
            # Keyed by the transcode (not the column): a frame used as img2 and as the next pair's
            # img1 is one blob; a raw and a transcoded copy of the same bytes are two.
            key = (repr(transcode.get(c)), o, off, ln)
            if key not in uid:
                uid[key] = len(seq)
                seq.append((c, o, off, ln, None))
            refs[c][new] = uid[key]
    rep = BakeReport(rows=n, columns=cols, unique_blobs=len(seq), blob_refs=n * len(cols), source_bytes=src_bytes,
                     unique_bytes=sum(s[3] for s in seq), out=out, gop=gop_reports or None,
                     transcoded={c: (v if isinstance(v, str) else f"h264 gop {v.gop:g} s"
                                     + (f" short side {v.short_side}" if v.short_side else "")) for c, v in transcode.items()})
    if dry_run:
        return rep
    blobs_dir = os.path.join(out, "blobs.lance")
    shutil.rmtree(blobs_dir, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    uri_of = [_obj_uri(src_uri, o) for o in objs]
    sch = pa.schema([pa.field("id", pa.int64()), pa.field("column", pa.string()),
                     blob_field("data", dedicated_size_threshold=1 << 40)])
    written = [0]

    new_index: dict = {}  # video uid -> its rebuilt media index
    stats: dict = {}  # video uid -> ingest stats of its new encode
    import concurrent.futures as cf
    import tempfile

    work = tempfile.mkdtemp(prefix="forebay-bake-", dir=tmpdir) if videos else None
    pool = cf.ThreadPoolExecutor(max(v.workers for v in videos.values())) if videos else None

    def video(u, b, v):
        from forebay.tools.ingest_lance import encode_video

        import forebay._forebay as fbn

        a, z = os.path.join(work, f"{u}.in"), os.path.join(work, f"{u}.mp4")
        with open(a, "wb") as f:
            f.write(b)
        try:
            encode_video(a, z, v.gop, v.short_side, v.crf, v.preset)
            ix, st = fbn.ingest(z)
            with open(z, "rb") as f:
                return f.read(), ix, st
        finally:
            for p in (a, z):
                if os.path.exists(p):
                    os.unlink(p)

    def batches():
        files: dict = {}
        try:
            for s in range(0, len(seq), 256):
                part = seq[s:s + 256]
                raw = []
                for c, o, off, ln, vu in part:
                    if vu is not None:
                        raw.append(None)
                        continue
                    f = files.get(o)
                    if f is None:
                        f = files[o] = M.open_ranged(uri_of[o], endpoint)
                    f.seek(off)
                    raw.append(f.read(ln))
                jobs = {j: pool.submit(video, s + j, raw[j], transcode[p[0]]) for j, p in enumerate(part)
                        if p[0] in videos and p[3]}
                data = []
                for j, (c, o, off, ln, vu) in enumerate(part):
                    if vu is not None:
                        b = new_index.pop(vu, b"")
                    elif j in jobs:
                        b, new_index[s + j], stats[s + j] = jobs[j].result()
                    else:
                        b = raw[j]
                        if c in transcode and ln:
                            b = _transcode(b, transcode[c])
                    written[0] += len(b)
                    data.append(b)
                yield pa.record_batch([pa.array(range(s, s + len(part)), pa.int64()),
                                       pa.array([p[0] for p in part]), blob_array(data)], schema=sch)
        finally:
            for f in files.values():
                f.close()

    try:
        lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches()), blobs_dir, schema=sch,
                            mode="overwrite", max_rows_per_file=rows_per_file)
    finally:
        if pool is not None:
            pool.shutdown()
            shutil.rmtree(work, ignore_errors=True)
    exe = manifest_bin or shutil.which("forebay-manifest")
    if exe is None:
        raise RuntimeError("bake needs forebay-manifest (pass manifest_bin= or put it on PATH)")
    subprocess.run([exe, blobs_dir, "--out", os.path.join(blobs_dir, "_forebay"), "--blob", "data", "--column", "id"],
                   check=True, capture_output=True)
    brows, bobjs, bmeta = _read_manifest(blobs_dir)
    bobjs = _objects_at(bobjs, bmeta["dataset_uri"], blobs_dir)
    ids = np.asarray(brows.column("id"))
    pos = np.empty(len(ids), np.int64)
    pos[ids] = np.arange(len(ids))  # unique id -> manifest row
    bo, boff, bln = (np.asarray(brows.column(f"data.{k}")) for k in ("object", "offset", "len"))
    blobs = {c: (bo[pos[refs[c]]].tolist(), boff[pos[refs[c]]].tolist(), bln[pos[refs[c]]].tolist()) for c in cols}
    scal = [c for c in meta["scalar_columns"] if c in rows_tbl.column_names]
    scalars = {c: [rows_tbl.column(c)[int(r)].as_py() for r in perm] for c in scal}
    for c in videos:  # the new encode's geometry / timing
        for k in ("width", "height", "fps", "duration_s"):
            if k in scalars:
                scalars[k] = [stats.get(int(u), {}).get(k, x) for u, x in zip(refs[c], scalars[k])]
    ks = kinds_of(src_uri)
    out_kinds = {c: ks[c] for c in cols if c in ks}
    for c, how in transcode.items():
        if isinstance(how, Video):
            out_kinds[c] = Kind("h264", out_kinds.get(c, Kind()).role)
            continue
        k = out_kinds.get(c, Kind(role="image"))
        out_kinds[c] = Kind("fbzc", k.role, k.dtype, k.shape) if how == "fbzc" else k
    M.write_manifest(os.path.abspath(out), blobs, scalars, bobjs, "forebay.bake", None, endpoint, out_kinds)
    rep.out_bytes = written[0]
    return rep


def _obj_uri(src_uri: str, obj: str) -> str:
    """A store-relative object name as a URI in the dataset's store."""
    scheme, store, _ = M.split(src_uri)
    if scheme == "file":
        return "/" + obj
    return f"{scheme}://{store}/{obj}"
