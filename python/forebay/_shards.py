"""Priming as shard / run / commit: the work plan, one shard's media file, and the manifest (`forebay.priming`).

A prime's work plan is saved beside its output, under `OUT/_forebay/prime/`, as Arrow tables:

| file | holds |
|---|---|
| `rows.arrow` | per primed row: `source_row`, and `ref.<column>`, the unique blob it reads |
| `blobs.arrow` | per unique blob, in first-use order: column, source object, offset, length, the video it indexes (derived media indexes), its first primed row, its source row; a follower of a resized image's frame and size (`follow`) |
| `objects.arrow` | the source objects' URIs |
| `transcodes.arrow`, `gops.arrow` | the transcodes, per column (`gops`: per-video GOPs) |
| `shards.arrow` | per shard: its first row, rows, and unique blob range |
| `spec.arrow` | one row: fingerprint, source, columns, roles, group size; written last |
| `done/<fingerprint>-NNNNN.arrow` | per finished shard: where each of its blobs landed, and the transcodes' sizes |

A shard is a contiguous run of row groups, so the blobs it writes (those first used in its rows) are a contiguous
range of unique blobs, and its media file is `data/<fingerprint>-NNNNN.arrow`. `run` is deterministic: a retry
rewrites the same file, and a shard with its `done` table is skipped. `commit` reads the done tables and writes
the manifest.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from forebay import _forebay, _table
from forebay._typing import I64, NDArray
from forebay.options import Codec, Encoder, Role, X264Preset
from forebay.tools import _manifest as M

if TYPE_CHECKING:
    from forebay.writer import Video
    from forebay.priming import Geometry
    from forebay.writer import Image

#: Unique blobs read (and transcoded) at a time; each batch's reads go in source order.
READ_BLOBS = 4096


PRIME_DIR = "_forebay/prime"
SPEC_VERSION = 2


@dataclass
class Spec:
    """A prime's work plan (see the module docs)."""

    src_uri: str
    endpoint: str | None
    out: str
    cols: list[str]
    roles: list[Role]
    derived: dict[str, str]
    transcode: dict[str, Image | Video]
    group_rows: int
    perm: I64
    refs: dict[str, I64]
    b_col: I64
    b_obj: I64
    b_off: I64
    b_len: I64
    b_vu: I64
    b_first: I64
    b_srow: I64
    objects: list[str]
    s_first: I64
    s_rows: I64
    s_u0: I64
    s_u1: I64
    passes: int = 1
    source_version: str = ""
    tags: list[str] = field(default_factory=list)
    t_order: I64 = field(default_factory=lambda: np.zeros(0, np.int64))
    t_end: I64 = field(default_factory=lambda: np.zeros(0, np.int64))
    fingerprint: str = ""
    #: A task's view (`load_task`): each of its blobs' staging task, and its staging task's blobs in read order.
    b_stage: I64 | None = None
    stage_blobs: I64 | None = None
    #: Per blob, for a follower of a resized image (`prime(sources=)`): its image's frame (width, height before)
    #: and size (after), packed by `pack_follow`; -1 for the other blobs. `None`: no follower is resized.
    b_follow: I64 | None = None
    #: Each resized follower's image (`prime(sources=)`).
    follows: dict[str, str] = field(default_factory=dict)

    @property
    def shards(self) -> int:
        """The number of shards."""
        return len(self.s_first)

    def data_path(self, i: int) -> str:
        """Shard `i`'s media file."""
        return f"{self.out.rstrip('/')}/data/{self.fingerprint[:16]}-{i:05d}.arrow"

    def done_path(self, i: int) -> str:
        """Shard `i`'s done table."""
        return f"{self.out.rstrip('/')}/{PRIME_DIR}/done/{self.fingerprint}-{i:05d}.arrow"

    @property
    def stages(self) -> int:
        """The number of staging tasks (two passes; 0 with one)."""
        return len(self.t_end)

    def stage_path(self, j: int) -> str:
        """Staging task `j`'s file."""
        return f"{self.out.rstrip('/')}/{PRIME_DIR}/stage/{self.fingerprint}-{j:05d}.bin"

    def stage_done_path(self, j: int) -> str:
        """Staging task `j`'s done table."""
        return f"{self.out.rstrip('/')}/{PRIME_DIR}/done/{self.fingerprint}-stage-{j:05d}.arrow"


class Part:
    """The values of some ids of a global index space: a task's view of one of the plan's arrays.

    `part[k]` gives what `whole[k]` would for ids `k` it holds (an int or an array of them), so a worker indexes its
    shard's blobs and rows by their global ids without the whole plan. It supports nothing else of an array."""

    def __init__(self, ids: NDArray, values: NDArray) -> None:
        self.ids = np.asarray(ids, np.int64)
        self.values = np.asarray(values)
        # (a contiguous range, as a shard's rows and blobs are: an offset, no search)
        n = len(self.ids)
        self.base = (
            int(self.ids[0]) if n and int(self.ids[-1]) - int(self.ids[0]) == n - 1 else None
        )

    def __getitem__(self, k: Any) -> Any:
        if self.base is not None:
            if isinstance(k, (int, np.integer)):  # (a worker's per-row lookups: plain arithmetic)
                j = int(k) - self.base
                if 0 <= j < len(self.ids):
                    return self.values[j]
                raise KeyError(f"prime task view: id {k} outside the task")
            i = np.asarray(k) - self.base
            if np.any(i < 0) or np.any(i >= len(self.ids)):
                raise KeyError(f"prime task view: ids outside the task ({k})")
            return self.values[i]
        if not len(self.ids):
            if np.size(k):
                raise KeyError(f"prime task view: ids outside the task ({k})")
            return self.values[np.asarray(k, np.int64)]
        i = np.minimum(np.searchsorted(self.ids, k), len(self.ids) - 1)
        if not np.all(self.ids[i] == k):
            raise KeyError(f"prime task view: ids outside the task ({k})")
        return self.values[i]

    def __len__(self) -> int:
        return len(self.ids)

    def items(self) -> Iterator[tuple[int, Any]]:
        """`(id, value)` pairs."""
        return zip(self.ids.tolist(), self.values.tolist())


def object_tags(uris: Sequence[str], endpoint: str | None = None) -> list[str]:
    """Each source object's identity: its size and tag (`_table.stat`), so a replaced object changes the plan.

    A deflated zip member is identified by its zip. Many objects on an object store are listed under their common
    prefix (pages of a thousand) instead of one HEAD each.

    Raises:
        FileNotFoundError: An object is missing."""
    base = [u.split("#", 1)[0] for u in uris]
    remote = [u for u in base if "://" in u and not u.startswith("file://")]
    if len(remote) > 256:
        pre = os.path.commonprefix(remote)
        pre = pre[: pre.rfind("/") + 1]
        got = {pre + p: f"{n}:{t}" for p, n, t in _table.listing_stat(pre, endpoint)}
        missing = [u for u in remote if u not in got]
        for u in missing:  # (listed after a delete, or not under the prefix as written)
            n, t = _table.stat(u, endpoint)
            got[u] = f"{n}:{t}"
    else:
        got = {}

    def one(u: str) -> str:
        if u in got:
            return got[u]
        n, t = _table.stat(u, endpoint)
        return f"{n}:{t}"

    with cf.ThreadPoolExecutor(32) as pool:
        return list(pool.map(one, base))


def check_sources(spec: Spec, objects: Sequence[int] | None = None) -> None:
    """Raise if the source objects (all, or the indices `objects`) are not the ones the plan was made from.

    Raises:
        RuntimeError: An object was replaced or removed since `forebay.priming.shard`."""
    from forebay.priming import _obj_uri

    ids = (
        list(range(len(spec.objects))) if objects is None else sorted(set(int(o) for o in objects))
    )
    if not spec.tags or not ids:
        return
    try:
        now = object_tags([_obj_uri(spec.src_uri, spec.objects[o]) for o in ids], spec.endpoint)
    except FileNotFoundError as e:
        raise RuntimeError(
            f"prime {spec.out}: a source object is gone since the prime was planned ({e}): "
            "plan it again (forebay.prime or forebay.priming.shard)"
        ) from e
    changed = [spec.objects[o] for o, t in zip(ids, now) if t != spec.tags[o]]
    if changed:
        raise RuntimeError(
            f"prime {spec.out}: {len(changed)} source objects changed since the prime was planned "
            f"(e.g. {changed[:3]}): plan it again (forebay.prime or forebay.priming.shard)"
        )


def cut_shards(
    b_first: I64, b_len: I64, n: int, group_rows: int, shard_bytes: int
) -> tuple[I64, I64, I64, I64]:
    """Shard boundaries: whole row groups, cut once a shard's unique source bytes reach `shard_bytes`.

    Returns:
        `(first row, rows, first unique blob, end unique blob)` per shard."""
    first, rows, u0s, u1s = [], [], [], []
    cum = np.concatenate([[0], np.cumsum(b_len)])
    start = 0
    for g0 in range(0, n, group_rows):
        g1 = min(n, g0 + group_rows)
        u_a = int(np.searchsorted(b_first, start, "left"))
        u_b = int(np.searchsorted(b_first, g1, "left"))
        if cum[u_b] - cum[u_a] >= shard_bytes or g1 == n:
            first.append(start)
            rows.append(g1 - start)
            u0s.append(u_a)
            u1s.append(u_b)
            start = g1
    return (
        np.asarray(first, np.int64),
        np.asarray(rows, np.int64),
        np.asarray(u0s, np.int64),
        np.asarray(u1s, np.int64),
    )


# ---------------------------------------------------------------------------------------------
# transcodes as Arrow


def _geometry(g: Geometry | None) -> tuple[str | None, list[int], int, list[int]]:
    from forebay.priming import Letterbox, ShortSide, Squash, Whole

    if g is None:
        return None, [], -1, []
    if isinstance(g, ShortSide):
        return "short_side", [], g.short, list(g.out)
    if isinstance(g, Whole):
        return "whole", [], -1, list(g.out)
    assert isinstance(g, (Letterbox, Squash))
    return ("letterbox" if isinstance(g, Letterbox) else "squash"), list(g.resize), -1, list(g.out)


def _geometry_of(
    kind: str | None, resize: Sequence[int], short: int, out: Sequence[int]
) -> Geometry | None:
    from forebay.priming import Letterbox, ShortSide, Squash, Whole

    o = (int(out[0]), int(out[1])) if len(out) else (0, 0)
    if kind is None:
        return None
    if kind == "short_side":
        return ShortSide(short, o)
    if kind == "whole":
        return Whole(o)
    rs = (int(resize[0]), int(resize[1]))
    return Letterbox(rs, o) if kind == "letterbox" else Squash(rs, o)


def default_workers(transcode: Mapping[str, Image | Video]) -> int:
    """The transcode pool size when `workers` is not given: the largest video transcode's, else 8."""
    from forebay.writer import Video

    return max([v.workers for v in transcode.values() if isinstance(v, Video)] or [8])


def encode_transcodes(t: Mapping[str, Image | Video]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The transcodes as two tables: one row per column, and the per-video GOPs."""
    from forebay.writer import Video
    from forebay.writer import Image

    cols: dict[str, list[Any]] = {
        k: []
        for k in (
            "column",
            "kind",
            "codec",
            "short_side",
            "max_side",
            "quality",
            "workers",
            "chunk_kb",
            "geometry",
            "resize",
            "short",
            "geometry_out",
            "gop",
            "gop_s",
            "crf",
            "preset",
            "encoder",
            "ffmpeg",
        )
    }
    gops: dict[str, list[Any]] = {"column": [], "row": [], "gop_s": []}

    def add(**kw: Any) -> None:
        for k in cols:
            cols[k].append(
                kw.get(
                    k,
                    {"resize": [], "geometry_out": [], "gop_s": float("nan")}.get(
                        k,
                        None
                        if k in ("codec", "geometry", "gop", "preset", "encoder", "ffmpeg")
                        else -1,
                    ),
                )
            )

    for c, v in t.items():
        if isinstance(v, Image):
            g, rs, sh, go = _geometry(v.geometry)
            add(
                column=c,
                kind="image",
                codec=v.codec.value,
                short_side=v.short_side or -1,
                max_side=v.max_side or -1,
                quality=v.quality,
                chunk_kb=v.chunk_kb,
                geometry=g,
                resize=rs,
                short=sh,
                geometry_out=go,
            )
        else:
            assert isinstance(v, Video)
            if isinstance(v.gop, dict):
                how, s = "per_video", float("nan")
                for r, x in v.gop.items():
                    gops["column"].append(c)
                    gops["row"].append(int(r))
                    gops["gop_s"].append(float(x))
            elif v.gop is None:
                how, s = "encoder", float("nan")
            else:
                assert isinstance(
                    v.gop, (int, float)
                )  # (AUTO / PER_VIDEO are resolved before a spec is saved)
                how, s = "seconds", float(v.gop)
            add(
                column=c,
                kind="video",
                short_side=v.short_side or -1,
                workers=v.workers,
                gop=how,
                gop_s=s,
                crf=v.crf,
                preset=X264Preset.of(v.preset, "Video(preset=)").value,
                encoder=v.encoder.value,
                ffmpeg=v.ffmpeg,
            )
    ints = ("short_side", "max_side", "quality", "workers", "chunk_kb", "short", "crf")
    table = {
        k: (
            np.asarray(v, np.int64)
            if k in ints
            else np.asarray(v, np.float64)
            if k == "gop_s"
            else v
        )
        for k, v in cols.items()
    }
    return table, {
        "column": gops["column"],
        "row": np.asarray(gops["row"], np.int64),
        "gop_s": np.asarray(gops["gop_s"], np.float64),
    }


def decode_transcodes(t: _table.Table, gops: _table.Table) -> dict[str, Image | Video]:
    """`encode_transcodes`' inverse."""
    from forebay.writer import Video
    from forebay.writer import Image

    col = {k: _table.tolist(v) for k, v in t.items()}
    per: dict[str, dict[int, float]] = {}
    for c, r, s in zip(
        _table.tolist(gops["column"]), _table.tolist(gops["row"]), _table.tolist(gops["gop_s"])
    ):
        per.setdefault(c, {})[int(r)] = float(s)
    out: dict[str, Image | Video] = {}

    def opt(x: int) -> int | None:
        return None if x < 0 else int(x)

    for i, c in enumerate(col["column"]):
        if col["kind"][i] == "image":
            out[c] = Image(
                Codec(col["codec"][i]),
                short_side=opt(col["short_side"][i]),
                max_side=opt(col["max_side"][i]),
                quality=int(col["quality"][i]),
                chunk_kb=int(col["chunk_kb"][i]),
                geometry=_geometry_of(
                    col["geometry"][i],
                    col["resize"][i],
                    int(col["short"][i]),
                    col["geometry_out"][i],
                ),
            )
        else:
            how = col["gop"][i]
            gop: float | dict[int, float] | None = (
                per.get(c, {})
                if how == "per_video"
                else None
                if how == "encoder"
                else float(col["gop_s"][i])
            )
            out[c] = Video(
                gop=gop,
                short_side=opt(col["short_side"][i]),
                crf=int(col["crf"][i]),
                preset=X264Preset(col["preset"][i]),
                encoder=Encoder(col["encoder"][i]),
                ffmpeg=col["ffmpeg"][i],
                workers=int(col["workers"][i]),
            )
    return out


# ---------------------------------------------------------------------------------------------
# saving and loading the plan


def pack_follow(frame_w: Any, frame_h: Any, size_w: Any, size_h: Any) -> I64:
    """A follower's image frame and size as one int64 (16 bits each, so up to 65535 pixels a side)."""
    parts = [np.asarray(x, np.int64) for x in (frame_w, frame_h, size_w, size_h)]
    if any(((x < 1) | (x > 0xFFFF)).any() for x in parts):
        raise ValueError("prime: an image side of 1 to 65535 pixels to resize its followers with")
    packed: I64 = (parts[0] << 48) | (parts[1] << 32) | (parts[2] << 16) | parts[3]
    return packed


def unpack_follow(v: int) -> tuple[int, int, int, int]:
    """`pack_follow`'s (frame width, frame height, size width, size height)."""
    return (v >> 48) & 0xFFFF, (v >> 32) & 0xFFFF, (v >> 16) & 0xFFFF, v & 0xFFFF


def _tables(spec: Spec) -> dict[str, dict[str, Any]]:
    tr, gops = encode_transcodes(spec.transcode)
    follow = {} if spec.b_follow is None else {"follow": spec.b_follow}
    return {
        "rows": {"source_row": spec.perm, **{f"ref.{c}": spec.refs[c] for c in spec.cols}},
        "blobs": {
            "column": spec.b_col,
            "object": spec.b_obj,
            "offset": spec.b_off,
            "len": spec.b_len,
            "video": spec.b_vu,
            "first_row": spec.b_first,
            "source_row": spec.b_srow,
            **follow,
        },
        "objects": {"uri": list(spec.objects), "tag": list(spec.tags)},
        "transcodes": tr,
        "gops": gops,
        "shards": {
            "first_row": spec.s_first,
            "rows": spec.s_rows,
            "first_blob": spec.s_u0,
            "end_blob": spec.s_u1,
        },
        "stage_order": {"blob": spec.t_order},
        "stages": {"end": spec.t_end},
    }


def save(spec: Spec, tasks: bool = False) -> None:
    """Fingerprint the plan and write it under `OUT/_forebay/prime/`; `spec.arrow` goes last.

    `tasks`: also write each shard's and staging task's slice of the plan (`_save_tasks`), so a worker reads only
    its own (`load_task`)."""
    root = f"{spec.out.rstrip('/')}/{PRIME_DIR}"
    encoded = {k: _table.encode(v) for k, v in _tables(spec).items()}
    h = hashlib.blake2b(digest_size=16)
    h.update(
        repr(
            (
                SPEC_VERSION,
                spec.src_uri,
                spec.source_version,
                spec.cols,
                [r.value for r in spec.roles],
                sorted(spec.derived.items()),
                spec.group_rows,
                spec.passes,
            )
        ).encode()
    )
    for k in sorted(encoded):
        h.update(k.encode())
        h.update(encoded[k])
    spec.fingerprint = h.hexdigest()
    if "://" not in root:
        os.makedirs(f"{root}/done", exist_ok=True)
    for k, b in encoded.items():
        _table.put(f"{root}/{k}.arrow", b, spec.endpoint)
    if tasks:
        _save_tasks(spec)
    _table.write(
        f"{root}/spec.arrow",
        {
            "version": np.asarray([SPEC_VERSION], np.int64),
            "fingerprint": [spec.fingerprint],
            "source": [spec.src_uri],
            "source_version": [spec.source_version],
            "endpoint": [spec.endpoint],
            "out": [spec.out],
            "columns": [list(spec.cols)],
            "roles": [[r.value for r in spec.roles]],
            "derived": [[spec.derived.get(c, "") for c in spec.cols]],
            **({"follows": [[spec.follows.get(c, "") for c in spec.cols]]} if spec.follows else {}),
            "group_rows": np.asarray([spec.group_rows], np.int64),
            "passes": np.asarray([spec.passes], np.int64),
        },
        spec.endpoint,
    )


def _task_path(
    spec_or_out: "Spec | str", kind: str, i: int, part: str, fingerprint: str = ""
) -> str:
    out, fp = (
        (spec_or_out.out, spec_or_out.fingerprint)
        if isinstance(spec_or_out, Spec)
        else (spec_or_out, fingerprint)
    )
    return f"{out.rstrip('/')}/{PRIME_DIR}/task/{fp}-{kind}-{i:05d}-{part}.arrow"


def _save_tasks(spec: Spec) -> None:
    """Write each task's slice of the plan.

    A shard's rows (their blob per column) and blobs, a staging task's blobs, and the source objects those blobs
    read. Written in parallel; the paths carry the fingerprint."""
    derived = _derived_of(spec) if spec.derived else {}
    stage = None
    if (
        spec.stages
    ):  # (derived index blobs are produced with their video: no staging task of their own)
        stage = np.where(
            spec.b_vu >= 0, -1, stage_of(spec, np.arange(len(spec.b_col), dtype=np.int64))
        )

    def blobs(ids: I64) -> tuple[dict[str, Any], dict[str, Any]]:
        objs = np.unique(spec.b_obj[ids])
        tbl = {
            "id": ids,
            "column": spec.b_col[ids],
            "object": spec.b_obj[ids],
            "offset": spec.b_off[ids],
            "len": spec.b_len[ids],
            "video": spec.b_vu[ids],
            "first_row": spec.b_first[ids],
            "source_row": spec.b_srow[ids],
            "stage": stage[ids] if stage is not None else np.full(len(ids), -1, np.int64),
        }
        if spec.b_follow is not None:
            tbl["follow"] = spec.b_follow[ids]
        o = {
            "id": objs,
            "uri": [spec.objects[int(x)] for x in objs],
            "tag": [spec.tags[int(x)] for x in objs] if spec.tags else [""] * len(objs),
        }
        return tbl, o

    def shard(i: int) -> None:
        r0, r1 = int(spec.s_first[i]), int(spec.s_first[i] + spec.s_rows[i])
        tbl, o = blobs(np.arange(int(spec.s_u0[i]), int(spec.s_u1[i]), dtype=np.int64))
        _table.write(
            _task_path(spec, "shard", i, "rows"),
            {
                "row": np.arange(r0, r1, dtype=np.int64),
                **{f"ref.{c}": spec.refs[c][r0:r1] for c in spec.cols},
            },
            spec.endpoint,
        )
        _table.write(_task_path(spec, "shard", i, "blobs"), tbl, spec.endpoint)
        _table.write(_task_path(spec, "shard", i, "objects"), o, spec.endpoint)

    def staging(j: int) -> None:
        t0 = 0 if j == 0 else int(spec.t_end[j - 1])
        us = spec.t_order[t0 : int(spec.t_end[j])]
        ids = np.unique(
            np.concatenate(
                [us, np.asarray([d for u in us.tolist() for d in derived.get(u, ())], np.int64)]
            )
        )
        tbl, o = blobs(ids)
        _table.write(_task_path(spec, "stage", j, "order"), {"blob": us}, spec.endpoint)
        _table.write(_task_path(spec, "stage", j, "blobs"), tbl, spec.endpoint)
        _table.write(_task_path(spec, "stage", j, "objects"), o, spec.endpoint)

    if "://" not in spec.out:
        os.makedirs(f"{spec.out.rstrip('/')}/{PRIME_DIR}/task", exist_ok=True)
    with cf.ThreadPoolExecutor(16) as pool:
        list(pool.map(shard, range(spec.shards)))
        list(pool.map(staging, range(spec.stages)))


def load_task(out: str, endpoint: str | None, i: int, stage: bool = False) -> Spec:
    """Read one task's view of the plan saved under `OUT/_forebay/prime/`: shard `i`, or staging task `i`.

    The small tables (transcodes, shard and stage bounds) whole; the rows, blobs and objects only the task's, as
    `Part`s indexed by global ids. A plan saved without task slices (`forebay.prime`) is read whole.

    Raises:
        FileNotFoundError: `out` has no saved plan."""
    root = f"{out.rstrip('/')}/{PRIME_DIR}"
    head = _table.read(f"{root}/spec.arrow", endpoint)
    if int(head["version"][0]) != SPEC_VERSION:
        raise ValueError(f"{root}: a priming plan from another forebay version; shard it again")
    fp = _table.tolist(head["fingerprint"])[0]
    kind = "stage" if stage else "shard"
    try:
        b = _table.read(_task_path(out, kind, i, "blobs", fp), endpoint)
    except FileNotFoundError:
        return load(out, endpoint)
    o = _table.read(_task_path(out, kind, i, "objects", fp), endpoint)
    t = {
        k: _table.read(f"{root}/{k}.arrow", endpoint)
        for k in ("transcodes", "gops", "shards", "stages")
    }
    cols = list(_table.tolist(head["columns"])[0])
    derived = {c: v for c, v in zip(cols, _table.tolist(head["derived"])[0]) if v}

    def i64(a: Any) -> I64:
        return np.asarray(a, np.int64)

    ids, oids = i64(b["id"]), i64(o["id"])

    def part(col: str) -> I64:
        return cast(
            "I64", Part(ids, i64(b[col]))
        )  # (indexed by global ids, as the whole plan's arrays are)

    refs: dict[str, I64] = {}
    stage_blobs: I64 | None = None
    if stage:
        stage_blobs = i64(_table.read(_task_path(out, kind, i, "order", fp), endpoint)["blob"])
    else:
        r = _table.read(_task_path(out, kind, i, "rows", fp), endpoint)
        rows = i64(r["row"])
        refs = {c: cast("I64", Part(rows, i64(r[f"ref.{c}"]))) for c in cols}
    s_ = t["shards"]
    tags = _table.tolist(o["tag"])
    return Spec(
        src_uri=_table.tolist(head["source"])[0],
        endpoint=_table.tolist(head["endpoint"])[0],
        out=_table.tolist(head["out"])[0],
        cols=cols,
        roles=[Role(x) for x in _table.tolist(head["roles"])[0]],
        derived=derived,
        transcode=decode_transcodes(t["transcodes"], t["gops"]),
        group_rows=int(head["group_rows"][0]),
        perm=np.zeros(0, np.int64),
        refs=refs,
        b_col=part("column"),
        b_obj=part("object"),
        b_off=part("offset"),
        b_len=part("len"),
        b_vu=part("video"),
        b_first=part("first_row"),
        b_srow=part("source_row"),
        objects=cast("list[str]", Part(oids, np.asarray(_table.tolist(o["uri"]), dtype=object))),
        tags=cast("list[str]", Part(oids, np.asarray(tags, dtype=object)) if any(tags) else []),
        source_version=_table.tolist(head["source_version"])[0],
        s_first=i64(s_["first_row"]),
        s_rows=i64(s_["rows"]),
        s_u0=i64(s_["first_blob"]),
        s_u1=i64(s_["end_blob"]),
        passes=int(head["passes"][0]),
        t_end=i64(t["stages"]["end"]),
        fingerprint=fp,
        b_stage=part("stage"),
        stage_blobs=stage_blobs,
        b_follow=part("follow") if "follow" in b else None,
        follows=_follows(head, cols),
    )


def _follows(head: Any, cols: Sequence[str]) -> dict[str, str]:
    """The saved plan's resized followers and their images."""
    if "follows" not in head:
        return {}
    return {c: v for c, v in zip(cols, _table.tolist(head["follows"])[0]) if v}


_CACHE: dict[tuple[str, str | None], Spec] = {}


def load(out: str, endpoint: str | None = None, cached: bool = True) -> Spec:
    """Read the plan saved under `OUT/_forebay/prime/` (the last one loaded is cached per process).

    Raises:
        FileNotFoundError: `out` has no saved plan."""
    root = f"{out.rstrip('/')}/{PRIME_DIR}"
    head = _table.read(f"{root}/spec.arrow", endpoint)
    fp = _table.tolist(head["fingerprint"])[0]
    key = (out.rstrip("/"), endpoint)
    if cached and key in _CACHE and _CACHE[key].fingerprint == fp:
        return _CACHE[key]
    if int(head["version"][0]) != SPEC_VERSION:
        raise ValueError(f"{root}: a priming plan from another forebay version; shard it again")
    t = {
        k: _table.read(f"{root}/{k}.arrow", endpoint)
        for k in (
            "rows",
            "blobs",
            "objects",
            "transcodes",
            "gops",
            "shards",
            "stage_order",
            "stages",
        )
    }
    cols = list(_table.tolist(head["columns"])[0])
    derived = {c: v for c, v in zip(cols, _table.tolist(head["derived"])[0]) if v}

    def i64(a: Any) -> I64:
        return np.asarray(a, np.int64)

    b, s = t["blobs"], t["shards"]
    spec = Spec(
        src_uri=_table.tolist(head["source"])[0],
        endpoint=_table.tolist(head["endpoint"])[0],
        out=_table.tolist(head["out"])[0],
        cols=cols,
        roles=[Role(r) for r in _table.tolist(head["roles"])[0]],
        derived=derived,
        transcode=decode_transcodes(t["transcodes"], t["gops"]),
        group_rows=int(head["group_rows"][0]),
        perm=i64(t["rows"]["source_row"]),
        refs={c: i64(t["rows"][f"ref.{c}"]) for c in cols},
        b_col=i64(b["column"]),
        b_obj=i64(b["object"]),
        b_off=i64(b["offset"]),
        b_len=i64(b["len"]),
        b_vu=i64(b["video"]),
        b_first=i64(b["first_row"]),
        b_srow=i64(b["source_row"]),
        objects=list(_table.tolist(t["objects"]["uri"])),
        tags=list(_table.tolist(t["objects"]["tag"])),
        source_version=_table.tolist(head["source_version"])[0],
        s_first=i64(s["first_row"]),
        s_rows=i64(s["rows"]),
        s_u0=i64(s["first_blob"]),
        s_u1=i64(s["end_blob"]),
        passes=int(head["passes"][0]),
        t_order=i64(t["stage_order"]["blob"]),
        t_end=i64(t["stages"]["end"]),
        fingerprint=fp,
        b_follow=i64(b["follow"]) if "follow" in b else None,
        follows=_follows(head, cols),
    )
    _CACHE.clear()
    _CACHE[key] = spec
    return spec


def _list(d: str, endpoint: str | None) -> dict[str, int]:
    try:
        return dict(_table.listing(d, endpoint))
    except (FileNotFoundError, OSError):
        return {}


def _exists(uri: str, endpoint: str | None) -> bool:
    try:
        _table.size(uri, endpoint)
    except (FileNotFoundError, OSError):
        return False
    return True


def shard_done(spec: Spec, i: int) -> bool:
    """Whether shard `i`'s done table and media file exist.

    Two lookups of known objects, not listings, so a worker's check costs the same however many shards are done
    (`done_shards` lists them all, for the coordinator). Both names carry the prime's fingerprint; `commit` also
    checks the media file's size."""
    return _exists(spec.done_path(i), spec.endpoint) and _exists(spec.data_path(i), spec.endpoint)


def stage_done(spec: Spec, j: int) -> bool:
    """Whether staging task `j`'s done table exists (one lookup; `done_stages` lists them all)."""
    return _exists(spec.stage_done_path(j), spec.endpoint)


def done_shards(spec: Spec) -> set[int]:
    """The shards whose done tables and media files exist (two listings).

    A shard whose media file is gone is not done: `pending` lists it again. `commit` also checks the files' sizes."""
    names = _list(f"{spec.out.rstrip('/')}/{PRIME_DIR}/done", spec.endpoint)
    media = _list(f"{spec.out.rstrip('/')}/data", spec.endpoint)
    pre = f"{spec.fingerprint}-"
    done = {
        int(p[len(pre) : -len(".arrow")])
        for p in names
        if p.startswith(pre) and p.endswith(".arrow") and not p.startswith(f"{pre}stage-")
    }
    return {i for i in done if spec.data_path(i).rsplit("/", 1)[-1] in media}


# ---------------------------------------------------------------------------------------------
# run: one shard

#: In-process GOP probe encodes (`choose_per_video`), by fingerprint: `forebay.prime` hands them to its shards.
PROBES: dict[str, dict[str, dict[tuple[float, int], str]]] = {}


def _video_job(
    b: bytes, v: Video, row: int | None, probes: Mapping[tuple[float, int], str], work: str, u: int
) -> tuple[bytes, bytes, dict[str, Any]]:
    import forebay._forebay as fbn
    from forebay.tools.ingest_video import encode_video

    from forebay.options import Gop

    gv = v.gop
    g = gv.get(row) if isinstance(gv, dict) and row is not None else gv
    assert not isinstance(g, (dict, Gop))  # (AUTO / PER_VIDEO are resolved before a spec is saved)
    probe = probes.get((g, row)) if g is not None and row is not None else None
    if probe is not None and os.path.exists(probe):  # encoded at this GOP while choosing it
        ix, st = fbn.ingest(probe)
        with open(probe, "rb") as f:
            data = f.read()
        os.unlink(probe)
        return data, ix, st
    a, z = os.path.join(work, f"{u}.in"), os.path.join(work, f"{u}.mp4")
    with open(a, "wb") as f:
        f.write(b)
    try:
        encode_video(a, z, g, v.short_side, v.crf, v.preset, v.encoder, v.ffmpeg)
        ix, st = fbn.ingest(z)
        with open(z, "rb") as f:
            return f.read(), ix, st
    finally:
        for p in (a, z):
            if os.path.exists(p):
                os.unlink(p)


_STATS = ("width", "height", "fps", "duration_s")


@dataclass
class _Produced:
    """Transcoded (or copied) blob values, with the transcodes' sizes."""

    values: dict[int, bytes] = field(default_factory=dict)
    stats: dict[int, list[float]] = field(default_factory=dict)


def _derived_of(spec: Spec) -> dict[int, list[int]]:
    """Video blob to the rebuilt media index blobs that come from its encode."""
    out: dict[int, list[int]] = {}
    vu = spec.b_vu
    pairs = (
        ((i, v) for i, v in cast(Part, vu).items() if v >= 0)
        if spec.b_stage is not None  # (a task's view)
        else ((d, int(vu[d])) for d in np.flatnonzero(vu >= 0).tolist())
    )
    for d, v in pairs:
        out.setdefault(v, []).append(d)
    return out


def _produce(spec: Spec, us: Sequence[int], workers: int | None, temp_dir: str | None) -> _Produced:
    """Read blobs `us` in source order and transcode them.

    `us` holds no derived media indexes: a video's rebuilt media index is produced with the video."""
    from forebay.writer import Video
    from forebay.priming import _follow_job, _image_job, _obj_uri

    cols, transcode = spec.cols, spec.transcode
    role = dict(zip(cols, spec.roles))
    uri_of: Mapping[int, str] | Sequence[str] = (
        {k: _obj_uri(spec.src_uri, v) for k, v in cast(Part, spec.objects).items()}
        if spec.b_stage is not None
        else [_obj_uri(spec.src_uri, o) for o in spec.objects]
    )  # (a task's view: its objects, by id)
    probes = PROBES.get(spec.fingerprint, {})
    derived = _derived_of(spec) if spec.derived else {}
    out = _Produced()
    work = tempfile.mkdtemp(prefix="forebay-prime-", dir=temp_dir)
    nw = workers or default_workers(transcode)
    pool = cf.ThreadPoolExecutor(nw) if transcode or spec.b_follow is not None else None
    ua = np.asarray(us, np.int64)
    # Read in storage order, so each READ_BLOBS chunk covers one region of the source: in the order given (a
    # shard's first-use order, shuffled), every chunk's merged ranges would span whole objects again.
    if len(ua):
        ua = ua[np.lexsort((spec.b_off[ua], spec.b_obj[ua]))]
    reader = cf.ThreadPoolExecutor(READ_THREADS)
    try:
        for lo in range(0, len(ua), READ_BLOBS):
            part = ua[lo : lo + READ_BLOBS]
            raw = _read_blobs(spec, part, uri_of, reader)
            jobs: dict[int, cf.Future[Any]] = {}
            for u in part.tolist():
                c = cols[int(spec.b_col[u])]
                t = transcode.get(c)
                follow = -1 if spec.b_follow is None else int(spec.b_follow[u])
                if (
                    follow >= 0 and spec.b_len[u]
                ):  # (a follower of a resized image: its image's resize, once)
                    assert pool is not None
                    jobs[u] = pool.submit(_follow_job, raw[u], role[c], unpack_follow(follow))
                elif t is not None and spec.b_len[u]:
                    assert pool is not None
                    jobs[u] = (
                        pool.submit(
                            _video_job,
                            raw[u],
                            t,
                            int(spec.b_srow[u]) if spec.b_srow[u] >= 0 else None,
                            probes.get(c, {}),
                            work,
                            u,
                        )
                        if isinstance(t, Video)
                        else pool.submit(_image_job, raw[u], t, role[c])
                    )
            for u in part.tolist():
                if u in jobs:
                    res = jobs[u].result()
                    if isinstance(transcode.get(cols[int(spec.b_col[u])]), Video):
                        out.values[u], index, st = res
                    else:
                        (out.values[u], st), index = res, b""
                    out.stats[u] = [float(st.get(k, np.nan)) for k in _STATS]
                else:
                    out.values[u], index = raw[u], b""
                for d in derived.get(u, ()):
                    out.values[d] = index
            raw.clear()
    finally:
        reader.shutdown()
        if pool is not None:
            pool.shutdown()
        import shutil

        shutil.rmtree(work, ignore_errors=True)
    return out


#: Concurrent ranged reads of a shard's blobs.
READ_THREADS = 16
#: Reads closer than this merge into one range (as forebay's scheduler merges them), up to MERGE_MAX bytes.
MERGE_GAP = 256 << 10
MERGE_MAX = 64 << 20


def _read_blobs(
    spec: Spec, us: I64, uri_of: Mapping[int, str] | Sequence[str], pool: cf.ThreadPoolExecutor
) -> dict[int, bytes]:
    """Return the source bytes of blobs `us`, read several ranges at a time.

    The blobs are sorted by location and nearby ones merged into one ranged read; each read asks for exactly its
    range, so an object store serves no more bytes than are used."""
    order = us[np.lexsort((spec.b_off[us], spec.b_obj[us]))]
    runs: list[tuple[int, int, int, list[int]]] = []  # (object, start, end, blobs)
    for u in order.tolist():
        o, a = int(spec.b_obj[u]), int(spec.b_off[u])
        b = a + int(spec.b_len[u])
        if (
            runs
            and runs[-1][0] == o
            and a - runs[-1][2] <= MERGE_GAP
            and b - runs[-1][1] <= MERGE_MAX
        ):
            ro, rs, re_, rb = runs[-1]
            runs[-1] = (ro, rs, max(re_, b), rb + [u])
        else:
            runs.append((o, a, b, [u]))

    def get(run: tuple[int, int, int, list[int]]) -> dict[int, bytes]:
        o, a, b, members = run
        if "#deflate@" in uri_of[o]:  # (a deflated zip member: its inflated bytes)
            with M.open_ranged(uri_of[o], spec.endpoint) as f:
                f.seek(a)
                data = f.read(b - a)
        else:
            data = _table.get_range(uri_of[o], a, b - a, spec.endpoint) if b > a else b""
        return {
            u: data[int(spec.b_off[u]) - a : int(spec.b_off[u]) - a + int(spec.b_len[u])]
            for u in members
        }

    out: dict[int, bytes] = {}
    for got in pool.map(get, runs):
        out.update(got)
    return out


def framing_bytes(cols: int, group_rows: Sequence[int], files: int) -> int:
    """The Arrow IPC framing of media files holding row groups of `group_rows` rows with `cols` columns.

    Measured on empty groups: a group's framing (its record batch header and column offsets) depends only on its
    rows and columns, and a file adds its schema and footer. Values add their bytes plus padding to 64 bytes,
    counted here as 32 bytes per column per group on average; null slots' bitmaps are left out."""
    from forebay import _forebay

    def size(groups: int, rows: int) -> int:
        empty = ([b""] * rows, np.zeros(rows + 1, np.int64).tobytes(), b"")
        size, _ = _forebay.media_write([f"c{i}" for i in range(cols)], [[empty] * cols] * groups)
        return size

    counts: dict[int, int] = {}
    for r in group_rows:
        counts[int(r)] = counts.get(int(r), 0) + 1
    total, fixed = 0, 0
    for rows, k in counts.items():
        one, two = size(1, rows), size(2, rows)
        total += k * (two - one + 32 * cols)
        fixed = one - (two - one)
    return total + files * fixed


def shard_of(spec: Spec, blobs: Any) -> I64:
    """The shard each blob is written in (the one holding its first row)."""
    return np.asarray(np.searchsorted(spec.s_first, spec.b_first[blobs], "right") - 1, np.int64)


def run_shard(spec: Spec, i: int, workers: int | None = None, temp_dir: str | None = None) -> int:
    """Prime shard `i`: get its blobs, then write its media file, then its done table.

    The blobs come from the source, or with two passes from the staging files.

    Returns:
        Bytes of media written."""
    u0, u1 = int(spec.s_u0[i]), int(spec.s_u1[i])
    own = np.arange(u0, u1, dtype=np.int64)
    if spec.passes == 1 and "://" not in spec.src_uri.replace("file://", ""):
        check_sources(
            spec, spec.b_obj[own[spec.b_vu[own] < 0]].tolist()
        )  # (local: a stat per object, cheap)
    if spec.passes == 1:
        got = _produce(spec, own[spec.b_vu[own] < 0].tolist(), workers, temp_dir)
    else:
        got = _read_staged(spec, i, own)
    return _write_shard(spec, i, got)


def _write_shard(spec: Spec, i: int, got: _Produced) -> int:
    from forebay import _forebay

    r0, r1 = int(spec.s_first[i]), int(spec.s_first[i] + spec.s_rows[i])
    u0, u1 = int(spec.s_u0[i]), int(spec.s_u1[i])
    cols, values = spec.cols, got.values
    # The media file: groups of `group_rows`, each column of a group one contiguous range; a blob is written at
    # its first slot, later slots are null.
    groups, slots = [], []
    seen = np.zeros(u1 - u0, bool)
    for g0 in range(r0, r1, spec.group_rows):
        rows = range(g0, min(r1, g0 + spec.group_rows))
        group, here_c = [], []
        for c in cols:
            vals, valid, here = [], [], []
            for r in rows:
                u = int(spec.refs[c][r])
                if u0 <= u < u1 and not seen[u - u0]:
                    seen[u - u0] = True
                    vals.append(values.pop(u))
                    valid.append(1)
                    here.append(u)
                else:
                    vals.append(b"")
                    valid.append(0)
                    here.append(-1)
            offs = np.zeros(len(vals) + 1, np.int64)
            np.cumsum([len(v) for v in vals], out=offs[1:])
            group.append((vals, offs.tobytes(), b"" if all(valid) else bytes(valid)))
            here_c.append(np.asarray(here, np.int64))
        groups.append(group)
        slots.append(here_c)
    assert seen.all(), "a blob of the shard has no slot in its rows"
    size, ranges = _forebay.media_write(
        list(cols), groups, spec.data_path(i), spec.endpoint
    )  # (written in Rust)
    u_off = np.zeros(u1 - u0, np.int64)
    u_len = np.zeros(u1 - u0, np.int64)
    for ci in range(len(cols)):
        offs = np.frombuffer(ranges[ci][0], np.uint64).astype(np.int64)
        lens = np.frombuffer(ranges[ci][1], np.uint64).astype(np.int64)
        at = 0
        for here_c in slots:
            h = here_c[ci]
            k = len(h)
            w = h >= 0
            u_off[h[w] - u0] = offs[at : at + k][w]
            u_len[h[w] - u0] = lens[at : at + k][w]
            at += k
    stats = np.full((u1 - u0, len(_STATS)), np.nan)
    for u, st in got.stats.items():
        stats[u - u0] = st
    _table.write(
        spec.done_path(i),
        {
            "blob": np.arange(u0, u1, dtype=np.int64),
            "offset": u_off,
            "len": u_len,
            **{k: stats[:, j] for j, k in enumerate(_STATS)},
        },
        spec.endpoint,
        metadata={"file_bytes": str(size)},
    )
    return int(u_len.sum())


def _put_file(path: str, data: bytes, endpoint: str | None) -> None:
    """Write a whole file: an object put, or a local write then rename (never a partial file)."""
    if "://" in path:
        _table.put(path, data, endpoint)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------------------------------------
# two passes: staging


def stage_of(spec: Spec, blobs: Any) -> I64:
    """The staging task that reads each (non-derived) blob."""
    if spec.b_stage is not None:  # (a task's view: recorded per blob)
        return np.asarray(spec.b_stage[blobs], np.int64)
    pos = np.empty(len(spec.b_col), np.int64)
    pos[spec.t_order] = np.arange(len(spec.t_order))
    return np.asarray(np.searchsorted(spec.t_end, pos[blobs], "right"), np.int64)


def cut_stages(spec: Spec, stage_bytes: int) -> None:
    """Plan the first pass: the non-derived blobs in source order, cut into ranges of about `stage_bytes`."""
    real = np.flatnonzero(spec.b_vu < 0)
    order = real[np.lexsort((spec.b_off[real], spec.b_obj[real]))]
    cum = np.cumsum(spec.b_len[order])
    ends, base = [], 0
    for k in range(len(order)):
        if cum[k] - base >= stage_bytes or k == len(order) - 1:
            ends.append(k + 1)
            base = int(cum[k])
    spec.t_order = order.astype(np.int64)
    spec.t_end = np.asarray(ends, np.int64)


def run_stage(spec: Spec, j: int, workers: int | None = None, temp_dir: str | None = None) -> int:
    """Run staging task `j`: read its source range in order, transcode, and write one staging file.

    The file's sections hold each destination shard's blobs.

    Layout: a fixed index of `(offset, length)` u64 pairs, one per shard, then the sections. A section is a u64
    count, the values' lengths (u64 each), their sizes (`_STATS`, f64 each, NaN when absent), then the values, in
    blob order. A shard's blobs from this task are known from the plan, so the section needs no ids.

    Returns:
        Bytes staged."""
    if spec.stage_blobs is not None:  # (a task's view)
        us = spec.stage_blobs
    else:
        t0 = 0 if j == 0 else int(spec.t_end[j - 1])
        us = spec.t_order[t0 : int(spec.t_end[j])]
    got = _produce(spec, us.tolist(), workers, temp_dir)
    ids = np.asarray(sorted(got.values), np.int64)
    dest = shard_of(spec, ids)
    index = np.zeros((spec.shards, 2), np.uint64)
    parts: list[bytes] = []
    at = spec.shards * 16
    for s in np.unique(dest).tolist():
        mine = ids[dest == s]
        vals = [got.values[int(u)] for u in mine]
        st = np.asarray([got.stats.get(int(u), [np.nan] * len(_STATS)) for u in mine], np.float64)
        sec = (
            np.asarray([len(mine)], np.uint64).tobytes()
            + np.asarray([len(v) for v in vals], np.uint64).tobytes()
            + st.tobytes()
            + b"".join(vals)
        )
        index[s] = (at, len(sec))
        parts.append(sec)
        at += len(sec)
    _put_file(spec.stage_path(j), index.tobytes() + b"".join(parts), spec.endpoint)
    _table.write(
        spec.stage_done_path(j), {"blobs": np.asarray([len(ids)], np.int64)}, spec.endpoint
    )
    return at - spec.shards * 16


def _read_staged(spec: Spec, i: int, own: I64) -> _Produced:
    """Read shard `i`'s blobs from the staging files that hold them.

    Each file costs one ranged read of its index entry and one of the shard's section."""
    real = own[spec.b_vu[own] < 0]
    derived = _derived_of(spec) if spec.derived else {}
    out = _Produced()
    st = stage_of(spec, real)
    for j in np.unique(st).tolist():
        mine = real[st == j]
        want = np.asarray(
            sorted(set(mine.tolist()) | {d for u in mine.tolist() for d in derived.get(u, ())}),
            np.int64,
        )
        off, ln = np.frombuffer(
            _table.get_range(spec.stage_path(j), i * 16, 16, spec.endpoint), np.uint64
        ).tolist()
        sec = _table.get_range(spec.stage_path(j), int(off), int(ln), spec.endpoint)
        k = int(np.frombuffer(sec[:8], np.uint64)[0])
        if k != len(want):
            raise RuntimeError(
                f"staging file {j} holds {k} blobs for shard {i}, the plan says {len(want)}"
            )
        lens = np.frombuffer(sec[8 : 8 + 8 * k], np.uint64).astype(np.int64)
        stats = np.frombuffer(sec[8 + 8 * k : 8 + 8 * k + 8 * k * len(_STATS)], np.float64).reshape(
            k, len(_STATS)
        )
        p = 8 + 8 * k + 8 * k * len(_STATS)
        for u, n_, s_ in zip(want.tolist(), lens.tolist(), stats):
            out.values[u] = sec[p : p + n_]
            if not np.isnan(s_).all():
                out.stats[u] = s_.tolist()
            p += n_
    return out


def done_stages(spec: Spec) -> set[int]:
    """The staging tasks whose done tables exist (one listing)."""
    d = f"{spec.out.rstrip('/')}/{PRIME_DIR}/done"
    try:
        names = [p for p, _ in _table.listing(d, spec.endpoint)]
    except (FileNotFoundError, OSError):
        return set()
    pre = f"{spec.fingerprint}-stage-"
    return {
        int(p[len(pre) : -len(".arrow")])
        for p in names
        if p.startswith(pre) and p.endswith(".arrow")
    }


# ---------------------------------------------------------------------------------------------
# commit


@dataclass
class Committed:
    """What `commit` wrote: the staged manifest version, and what the done tables say.

    Attributes:
        out_bytes: The media payload: the bytes of the blobs written.
        stored_bytes: The media files' sizes, with their Arrow framing (null slots, offsets, footers).
        staged: The manifest version, published unless `commit_spec(publish=False)`.
        notes: Remarks (annotation sets carried)."""

    out_bytes: int
    stored_bytes: int
    staged: M.Staged
    notes: list[str] = field(default_factory=list)


def _resized_followers(spec: Spec) -> dict[str, str]:
    """Each follower a prime resizes with its image, and the image: the columns whose blobs carry `follow`."""
    if spec.b_follow is None:
        return {}
    out: dict[str, str] = {}
    for c, role in zip(spec.cols, spec.roles):
        r = spec.refs[c]
        if len(r) and (np.asarray(spec.b_follow[r]) >= 0).any():
            out[c] = spec.follows.get(c, "")
    return out


def commit_spec(
    spec: Spec,
    src: Any = None,
    publish: bool = True,
    check: "Callable[[M.Staged], None] | None" = None,
) -> Committed:
    """Write the manifest of a fully run prime: rows in the new order pointing at the shards' media files.

    The media files are checked against their done tables and the source objects against the plan; then the
    version is written with its label table, `check` runs on it while it is still unpublished, and its root makes
    it current last. A reader sees the previous version until then.

    Args:
        spec: The plan.
        src: The source as given to `prime` (for its annotation sets).
        publish: Write the version's root. `False` leaves it staged (`Committed.staged`, `M.publish`).
        check: Called with the staged version before it is published (Python readers see it, `M.pinned`); an
            exception leaves it unpublished.

    Raises:
        RuntimeError: Shards have not run, a shard's media file is missing or of the wrong size (its done table is
            removed, so `pending` lists it again), or a source object changed since the prime was planned."""
    from forebay import Dataset
    from forebay import sql as _sql
    from forebay.writer import Video
    from forebay.kinds import Kind, _kinds_at
    from forebay.options import DType
    from forebay.priming import PrimeReport
    from forebay.writer import Image
    from forebay.tools.union import _read_manifest

    done = done_shards(spec)
    missing = [i for i in range(spec.shards) if i not in done]
    if missing:
        raise RuntimeError(
            f"commit {spec.out}: {len(missing)} of {spec.shards} shards have not run (e.g. "
            f"{missing[:5]}): run forebay.priming.run on each of forebay.priming.pending(out) first"
        )
    n_blobs = len(spec.b_col)
    u_obj = np.full(n_blobs, -1, np.int64)
    u_off = np.zeros(n_blobs, np.int64)
    u_len = np.zeros(n_blobs, np.int64)
    stats = np.full((n_blobs, len(_STATS)), np.nan)
    objects = []
    media = _list(f"{spec.out.rstrip('/')}/data", spec.endpoint)
    tables, bad = [], []
    for i in range(spec.shards):
        t, tmeta = _table.decode(_table.get(spec.done_path(i), spec.endpoint))
        want = tmeta.get("file_bytes")
        if want is None or media.get(spec.data_path(i).rsplit("/", 1)[-1]) != int(want):
            bad.append(i)
        tables.append(t)
    if bad:
        for i in bad:
            _table.delete(spec.done_path(i), spec.endpoint)
        raise RuntimeError(
            f"commit {spec.out}: the media files of {len(bad)} shards are missing or not the size "
            f"their shard wrote (e.g. {bad[:5]}); nothing was published. Run "
            "forebay.priming.pending(out) again (it lists them now), then commit"
        )
    check_sources(spec)
    stored = sum(int(media[spec.data_path(i).rsplit("/", 1)[-1]]) for i in range(spec.shards))
    for i, t in enumerate(tables):
        u = np.asarray(t["blob"], np.int64)
        u_obj[u] = i
        u_off[u] = np.asarray(t["offset"], np.int64)
        u_len[u] = np.asarray(t["len"], np.int64)
        for j, k in enumerate(_STATS):
            stats[u, j] = np.asarray(t[k], np.float64)
        objects.append(M.object_name(spec.data_path(i)))
    cols, refs = spec.cols, spec.refs
    used = np.unique(np.concatenate([refs[c] for c in cols])) if cols else np.zeros(0, np.int64)
    assert (u_obj[used] >= 0).all(), "a blob was never written"
    blobs = {
        c: (u_obj[refs[c]].tolist(), u_off[refs[c]].tolist(), u_len[refs[c]].tolist()) for c in cols
    }
    rows_tbl, _, meta = _read_manifest(spec.src_uri, spec.endpoint)
    perm = spec.perm
    scalars: dict[str, Any] = {}
    for c in [c for c in meta["scalar_columns"] if c in rows_tbl]:
        v = rows_tbl[c]
        if isinstance(v, np.ndarray) and v.dtype != object:  # (numbers and bools keep their dtype)
            scalars[c] = v[np.asarray(perm, np.int64)]
        else:
            col = _table.tolist(v)
            scalars[c] = [col[int(r)] for r in perm]
    # Provenance: each primed row's row in the source (composed through a primed dataset of a primed dataset: the
    # source's own source_row is carried above), for side tables keyed by the original rows (forebay.source_rows).
    scalars.setdefault("source_row", [int(r) for r in perm])
    transcode = spec.transcode
    videos = [c for c, v in transcode.items() if isinstance(v, Video)]
    followers = _resized_followers(spec)
    geo = [c for c in transcode if c in cols]
    # A transcoded column's recorded sizes follow its transcode: its own `<column>_width` / `_height`, or the
    # dataset's `width` / `height` when they describe it (the first video, else the one transcoded column), which
    # also owns `fps` and `duration_s`. A resized follower's own sizes follow its resize.
    owner = videos[0] if videos else (geo[0] if len(geo) == 1 else None)
    geo += [c for c in followers if c not in transcode]
    for c in geo:
        names = _forebay.size_columns(c, list(scalars))
        own: dict[str, str] = {}
        if names is not None and (c == owner or names[0] == f"{c}_width"):
            own.update(width=names[0], height=names[1])
        if c == owner:
            own.update(fps="fps", duration_s="duration_s")
        for j, sk in enumerate(_STATS):
            dst = own.get(sk, "")
            if dst in scalars:
                got = stats[refs[c], j]
                scalars[dst] = [
                    x if np.isnan(g) else (int(g) if sk in ("width", "height") else float(g))
                    for g, x in zip(got.tolist(), scalars[dst])
                ]
    ks = _kinds_at(spec.src_uri, spec.endpoint)
    out_kinds: dict[str, Kind] = {c: ks[c] for c in cols if c in ks}
    for c, how in transcode.items():
        kd = out_kinds.get(c, Kind())
        if isinstance(how, Video):
            out_kinds[c] = Kind(Codec.H264)
        elif how.codec is Codec.RAW:
            assert how.geometry is not None  # (checked in Image.__post_init__)
            out_kinds[c] = Kind(Codec.RAW, DType.UINT8, (3, *how.geometry.out))
        else:
            out_kinds[c] = Kind(how.codec, kd.dtype, kd.shape)
    # The frame each resized image's followers map back to: the image's size in the first source (a prime of a
    # primed dataset keeps its source's, in the new row order), recorded once for the dataset.
    from forebay.priming import _Frame, _provenance, _provenance_table

    before = _provenance(spec.src_uri, spec.endpoint)
    frames: dict[str, _Frame] = {}
    for c, image in followers.items():
        kd = out_kinds.get(c, Kind())
        if spec.roles[cols.index(c)] is Role.MASK:  # (a resized mask is stored losslessly)
            out_kinds[c] = Kind(Codec.PNG, kd.dtype, kd.shape)
        if image in frames:
            frames[image] = replace(frames[image], followers=(*frames[image].followers, c))
            continue
        if image in before:
            p = np.asarray(perm, np.int64)
            old = before[image]
            frames[image] = _Frame((c,), old.width[p], old.height[p])
        else:
            b = spec.b_follow[spec.refs[c]] if spec.b_follow is not None else np.zeros(0, np.int64)
            frames[image] = _Frame(
                (c,), ((b >> 48) & 0xFFFF).astype(np.int64), ((b >> 32) & 0xFFFF).astype(np.int64)
            )
    for (
        image,
        old,
    ) in (
        before.items()
    ):  # (a repack that resizes nothing keeps the source's frames, rows reordered)
        if image not in frames and image in cols:
            p = np.asarray(perm, np.int64)
            frames[image] = _Frame(
                tuple(c for c in old.followers if c in cols), old.width[p], old.height[p]
            )
    rep = PrimeReport(
        rows=len(perm),
        columns=cols,
        unique_blobs=n_blobs,
        blob_refs=0,
        source_bytes=0,
        unique_bytes=0,
    )
    # (the source's kind corrections and annotation sets, re-joined on the primed rows by their source key)
    staged = M.stage_manifest(
        spec.out,
        blobs,
        scalars,
        objects,
        "forebay.prime",
        None,
        spec.endpoint,
        out_kinds,
        group_rows=spec.group_rows,
        carry=M.manifest_path(spec.src_uri.rstrip("/") + "/_forebay", spec.endpoint),
        carry_endpoint=spec.endpoint,
        categories=meta["category_columns"],
        texts=meta["text_columns"],
        extra={M.PROVENANCE_FILE: _provenance_table(frames)} if frames else None,
    )
    carried = sorted(
        {
            n.split("/")[1]
            for n, _, _, _ in _forebay.penstock_index(staged.path)
            if n.startswith("annotations/") and n.endswith("/meta.arrow")
        }
    )
    if carried:
        rep.notes.append(f"annotation sets carried: {', '.join(carried)} (re-joined by source key)")
    with M.pinned(staged.base, staged.dir):
        # The label table (Parquet): the primed rows' labels and annotations, for Dataset.sql and lake engines.
        _sql.write_labels(Dataset(spec.out, endpoint=spec.endpoint))
        if check is not None:
            check(staged)
    if publish:
        M.publish(staged)
    for j in range(spec.stages):  # (staging files are scratch: as large as the transcoded data)
        try:
            _table.delete(spec.stage_path(j), spec.endpoint)
        except FileNotFoundError:
            pass
    return Committed(
        out_bytes=int(u_len.sum()), stored_bytes=stored, staged=staged, notes=rep.notes
    )


__all__ = [
    "Spec",
    "commit_spec",
    "cut_shards",
    "decode_transcodes",
    "done_shards",
    "encode_transcodes",
    "load",
    "run_shard",
    "save",
]
