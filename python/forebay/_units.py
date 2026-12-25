"""Units from data: the plan's units compiled into the tables the engines read.

They are compiled from the dataset's annotation sets and columns.
Each spec compiles from the manifest alone into a video engine's unit table (each unit's row, span
and crop box, read natively per sample) or the image engine's clip units (clips of runs of frame
rows, or one-frame clips of a box of an image row). No media is read. The specs are
[`forebay.Rows`][forebay.Rows] and [`forebay.Clips`][forebay.Clips];
[`forebay.RowOffsets`][forebay.RowOffsets] compiles to the native neighbour-row gather.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from forebay.units import (
    Anywhere,
    CenterView,
    Clips,
    Even,
    Grid,
    Patches,
    Point,
    RowAt,
    RowOffsets,
    Rows,
    RowTime,
    ThreeViews,
    Tile,
    box_columns,
)

if TYPE_CHECKING:
    from forebay import Dataset, Pack, Pipeline, _UnitTable
    from forebay._typing import NDArray
    from forebay._clips import Box, ClipUnits
    from forebay._offsets import Offsets


def _boxes(
    source: dict[str, Any] | Any, crop: str, at: np.ndarray, what: str
) -> list[tuple[float, float, float, float]]:
    """Box `crop` of the entries `at` of `source` (a span set, or the dataset's attributes)."""
    cols = box_columns(crop)
    missing = [c for c in cols if c not in source]
    if missing:
        raise ValueError(
            f"CropBox({crop!r}): {what} has no column {missing[0]!r} (a box is the columns "
            f"{', '.join(cols)})"
        )
    xs = [np.asarray(source[c], float)[at] for c in cols]
    x0, y0, x1, y1 = xs
    return [(float(x0[i]), float(y0[i]), float(x1[i]), float(y1[i])) for i in range(len(at))]


def _spans(
    ds: Dataset | Pack, within: str | None, attrs: Any
) -> tuple[dict[str, Any] | None, np.ndarray, np.ndarray, np.ndarray]:
    """(the span set or None, each span's row, start, end in seconds).

    Whole rows span [0, frames / fps)."""
    if within is None:
        if "frames" not in attrs or "fps" not in attrs:
            raise ValueError(
                f"{ds._root}: whole-row clips need the manifest's frames and fps columns"
            )
        n = np.asarray(attrs["frames"], float)
        return None, np.arange(len(n)), np.zeros(len(n)), n / np.asarray(attrs["fps"], float)
    if within not in attrs.intervals:
        raise ValueError(
            f"within={within!r}: no annotation set of spans of that name "
            f"(have {sorted(attrs.intervals)})"
        )
    it = attrs.intervals[within]
    return (
        it,
        np.asarray(it["row"], np.int64),
        np.asarray(it["start"], float),
        np.asarray(it["end"], float),
    )


def _view_boxes(
    views: ThreeViews | CenterView, w: int, h: int
) -> list[tuple[float, float, float, float]]:
    """The views' boxes in source pixels of a `w` x `h` frame."""
    short = views.short
    sc = short / min(w, h)
    rw, rh = int(w * sc + 0.5), int(h * sc + 0.5)
    step = ((rw if rh == short else rh) - short) // 2
    along = [0, 2 * step, step] if isinstance(views, ThreeViews) else [step]
    out = []
    for d in along:
        x, y = (d, 0) if rh == short else (0, d)
        out.append((x / sc, y / sc, (x + short) / sc, (y + short) / sc))
    return out


def unit_table(ds: Dataset | Pack, clips: Clips, box: str | None = None) -> _UnitTable:
    """The video engine's unit table of `clips` over `ds`, from the manifest and annotation sets.

    `box`: the box each clip is cropped to (`CropBox`): its span's, or its row's without `within=`.

    Units run span by span (row by row without `within=`), each span's clips in time order and each
    clip's views in order, so a unit's view number is `clip * views + view`.

    Raises:
        ValueError: A named set or column is missing, or views need frame sizes the dataset does not
            record."""
    import forebay
    from forebay import _forebay

    attrs = forebay.attributes(ds)
    it, row, start, end = _spans(ds, clips.within, attrs)
    fps = np.asarray(attrs["fps"], float) if "fps" in attrs else None
    sizes = None
    if clips.views is not None:
        wh = _forebay.size_columns(clips.column, list(attrs.values))
        if wh is None:
            raise ValueError(
                f"views=: the dataset records no frame sizes of video column {clips.column!r}"
            )
        sizes = (np.asarray(attrs[wh[0]], np.int64), np.asarray(attrs[wh[1]], np.int64))
    crops = None
    if box is not None:
        crops = (
            _boxes(it, box, np.arange(len(row)), f"annotation set {clips.within!r}")
            if it is not None
            else _boxes(attrs, box, row, "the dataset")
        )
    if isinstance(clips.at, RowTime):
        table = _anchored(attrs, clips, clips.at)
        return table if crops is None else replace(table, box=tuple(crops))
    vid: list[int] = []
    st: list[float] = []
    en: list[float] = []
    boxed: list[tuple[float, float, float, float]] = []
    if len(clips.tiers) > 1:
        raise ValueError(
            "Clips(frames=(...)): frame-count tiers are a media plan's: "
            "batch them with Buckets(batch=)"
        )
    frames = clips.tiers[0]
    stride = clips.stride or 1
    span_frames = frames * stride
    for i, (r, a, b) in enumerate(zip(row.tolist(), start.tolist(), end.tolist())):
        views = (
            _view_boxes(clips.views, int(sizes[0][r]), int(sizes[1][r]))
            if clips.views is not None and sizes is not None
            else [crops[i] if crops is not None else None]
        )
        if isinstance(clips.at, Even):
            if fps is None:
                raise ValueError("Clips(at=forebay.Even()) needs the manifest's fps column")
            f = float(fps[r])
            n = int(round((b - a) * f))
            avg = (n - span_frames + 1) / clips.per_row
            offs = [
                int(k * avg + avg / 2) if n > span_frames - 1 else 0 for k in range(clips.per_row)
            ]
            # (exactly the clip: no slack to draw a start in)
            spans = [(a + o / f, a + (o + (frames - 1) * stride + 1) / f) for o in offs]
        else:
            spans = [(a, b)] * clips.per_row
        for s0, s1 in spans:
            for v in views:
                vid.append(int(r))
                st.append(s0)
                en.append(s1)
                if v is not None:
                    boxed.append(v)
    return forebay._UnitTable(tuple(vid), tuple(st), tuple(en), tuple(boxed) if boxed else None)


def _anchored(attrs: Any, clips: Clips, at: RowTime) -> _UnitTable:
    """The units of `Clips(offsets=, at=RowTime(...))`: one per row.

    A unit's frames are at the row's anchor plus the offsets. It spans its frames' times and one
    frame period past the last, with a thousandth of a period to spare, so that float rounding
    cannot cut it short. An episode (the rows of one `clamp` value) spans its first anchor to one
    period past its last: the frames it may read.

    Raises:
        ValueError: A named column, or the manifest's fps column, is missing."""
    import forebay

    assert clips.offsets is not None
    for c in (at.column, at.clamp, "fps"):
        if c is not None and c not in attrs:
            raise ValueError(f"Clips(at=forebay.RowTime(...)): the dataset has no column {c!r}")
    t = np.asarray(attrs[at.column], np.float64)
    period = 1.0 / np.asarray(attrs["fps"], np.float64)
    off = clips.offsets
    start = t + off[0]
    end = start + (off[-1] - off[0]) + period * 1.001
    clamp = None
    if at.clamp is not None:
        g = np.asarray(attrs[at.clamp])
        _, inv = np.unique(g, return_inverse=True)
        lo = np.full(inv.max() + 1 if len(inv) else 0, np.inf)
        hi = np.full_like(lo, -np.inf)
        np.minimum.at(lo, inv, t)
        np.maximum.at(hi, inv, t + period)
        clamp = tuple(zip(lo[inv].tolist(), hi[inv].tolist()))
    return forebay._UnitTable(
        tuple(range(len(t))), tuple(start.tolist()), tuple(end.tolist()), clamp=clamp
    )


def clip_units(ds: Dataset | Pack, rows: Rows, box: str | None, column: str) -> ClipUnits:
    """The image engine's one-frame clip units of `rows` over `ds`.

    One unit per row, or per region of `within=`: the box `box` (`CropBox`) of its row's image, or
    the whole image of `column` without one.

    Raises:
        ValueError: A named set or column is missing."""
    import forebay
    from forebay._clips import ClipUnits
    from forebay.annotations import dataset_rows

    attrs = forebay.attributes(ds)
    it = None
    if rows.within is None:
        first = np.arange(dataset_rows(ds))
    elif rows.within not in attrs.intervals:
        raise ValueError(
            f"within={rows.within!r}: no annotation set of that name "
            f"(have {sorted(attrs.intervals)})"
        )
    else:
        it = attrs.intervals[rows.within]
        first = np.asarray(it["row"], np.int64)
    if box is None:
        boxes = _whole(attrs, column, first)
    elif it is None:
        boxes = _boxes(attrs, box, first, "the dataset")
    else:
        boxes = _boxes(it, box, np.arange(len(first)), f"annotation set {rows.within!r}")
    return ClipUnits(first=first, rows=np.ones(len(first), np.int64), box=boxes)


def row_boxes(ds: Dataset | Pack, box: str, rows: Sequence[int]) -> tuple[Box, ...]:
    """The box `box` of each of `rows`, from the dataset's columns."""
    import forebay

    return tuple(_boxes(forebay.attributes(ds), box, np.asarray(rows, np.int64), "the dataset"))


def _whole(attrs: Any, column: str, rows: NDArray) -> list[Box] | None:
    """The whole image of `column` on each of `rows`; None when the dataset records no sizes."""
    from forebay import _forebay

    wh = _forebay.size_columns(column, list(attrs.keys()))
    if wh is None:
        return None
    w, h = (np.asarray(attrs[c], float)[rows] for c in wh)
    return [(0.0, 0.0, float(x), float(y)) for x, y in zip(w, h)]


def image_patches(p: Pipeline, u: Patches, column: str) -> int | NDArray:
    """How many patches `u` each image of `column` gives an epoch: one number, or one per row.

    Raises:
        ValueError: `at` places patches by a label index, the plan samples a grid's rows unevenly,
            the dataset records no image sizes, or an image the plan reads is smaller than the
            patch."""
    from forebay import _forebay

    if not isinstance(u.at, (Anywhere, Point, Grid)):
        raise ValueError(
            f"Pipeline: Patches(at=forebay.{type(u.at).__name__}(...)) centres patches of volumes; "
            "patches of images take forebay.Anywhere(), forebay.Point(...) or forebay.Grid()"
        )
    h, w = u.image()
    uneven = [
        f"{n}="
        for n in ("weights", "epoch_size", "order")
        if isinstance(u.at, Grid) and getattr(p.plan, n) is not None
    ]
    if uneven:
        raise ValueError(
            f"Pipeline: Patches(at=forebay.Grid()) gives every patch once, so Plan({uneven[0]}) "
            "does not apply: choose rows with where= or rows=, or use random patches"
        )
    attrs = p._attributes()
    names = _forebay.size_columns(column, list(attrs.keys()))
    if names is None:
        raise ValueError(
            f"Pipeline: patches of images are planned by the images' sizes, and the dataset has "
            f"none for column {column!r}: give it columns width and height"
        )
    wide, high = (np.asarray(attrs[n], np.int64) for n in names)
    small = (wide < w) | (high < h)
    weights = p._spec()[0]
    if weights is not None:
        small &= np.asarray(weights) > 0
    if small.any():
        i = int(small.argmax())
        raise ValueError(
            f"Pipeline: {int(small.sum()):,} images are smaller than the patch (height {h}, width "
            f"{w}), such as row {i} (height {high[i]}, width {wide[i]}): leave them out with "
            f"Plan(where='{names[0]} >= {w} and {names[1]} >= {h}')"
        )
    if not isinstance(u.at, Grid):
        return u.per_row
    dy, dx = grid_steps(u)
    counts: NDArray = (np.maximum(high - h, 0) // dy + 1) * (np.maximum(wide - w, 0) // dx + 1)
    return counts


def grid_steps(u: Patches) -> tuple[int, int]:
    """The steps `(down, across)` of a grid `u` over images.

    Raises:
        ValueError: `stride` does not have two entries."""
    assert isinstance(u.at, Grid)
    h, w = u.image()
    stride = u.at.stride if isinstance(u.at.stride, tuple) else (u.at.stride,) * 2
    if len(stride) != 2:
        raise ValueError(f"Grid(stride={u.at.stride}): patches of images take 2 strides")
    return stride[0] or h, stride[1] or w


def logical_order(
    ds: Dataset | Pack, spec: RowOffsets
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows in logical episode order.

    Returns (`order`, each row's place in it, the group of each row in order).

    Raises:
        ValueError: A column is missing, two rows of a group share an `order` value, or (without
            `order`) a group's rows are not contiguous, as after a priming that permuted the
            rows."""
    from forebay.annotations import _manifest_scalars

    table = _manifest_scalars(ds, text=False)
    for c in (spec.group, spec.order):
        if c is not None and c not in table:
            raise ValueError(f"RowOffsets: the dataset has no column {c!r}")
    g = np.asarray(table[spec.group])
    if spec.order is None:
        order = np.arange(len(g))
        runs = g[np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]] if len(g) else g
        if len(np.unique(runs)) != len(runs):
            raise ValueError(
                f"RowOffsets(group={spec.group!r}): the rows of a group are not contiguous "
                "(a primed or shuffled layout): give order= (a column that orders each group's "
                "rows, such as the frame index)"
            )
    else:
        o = np.asarray(table[spec.order])
        order = np.lexsort((o, g))
        go, oo = g[order], o[order]
        if len(order) > 1 and np.any((go[1:] == go[:-1]) & (oo[1:] == oo[:-1])):
            raise ValueError(
                f"RowOffsets(order={spec.order!r}): two rows of a group share an order value"
            )
    positions = np.empty(len(order), np.int64)
    positions[order] = np.arange(len(order))
    return order, positions, g[order]


def filled(name: str, values: NDArray, null: NDArray, missing: int) -> NDArray:
    """`values` with `missing` where `null` is True; a bool column's missing values are False.

    Raises:
        ValueError: A value is missing and the column's dtype cannot hold `missing`."""
    if not null.any():
        return values
    if values.dtype.kind == "b":
        missing = 0
    elif not np.iinfo(values.dtype).min <= missing <= np.iinfo(values.dtype).max:
        raise ValueError(
            f"forebay.Fields({name!r}): {int(null.sum()):,} values are missing, and the column's "
            f"{values.dtype} cannot hold missing={missing}: pass Fields({name!r}, missing=) a "
            f"value from {np.iinfo(values.dtype).min} to {np.iinfo(values.dtype).max}, or store "
            "the column in a signed type"
        )
    return np.where(null, values.dtype.type(missing), values)


def row_offsets(
    ds: Dataset | Pack,
    column: str,
    spec: RowOffsets,
    key: str = "row",
    out: str | None = None,
    missing: int = -1,
) -> Offsets:
    """The stage that adds `column` at each sample's neighbour rows (`spec`), as `batch[out]`.

    It comes with its padding mask. `column` is a number column of the dataset or a list column
    whose lists all have one length; its values are read once, here, from the manifest, and gathered
    natively per batch. `key` is the batch key of each sample's row.

    Raises:
        ValueError: `column` is missing or its lists differ in length, or as `logical_order`."""
    from forebay.annotations import _manifest_scalars
    from forebay._offsets import Offsets

    table = _manifest_scalars(ds, text=False)
    if column not in table:
        raise ValueError(f"RowOffsets: the dataset has no column {column!r}")
    held = table[column]
    v = np.asarray(np.ma.getdata(held))
    if isinstance(held, np.ma.MaskedArray) and v.dtype.kind in "biu":
        v = filled(column, v, np.ma.getmaskarray(held), missing)
    if v.dtype == object:
        lens = {len(x) for x in v}
        if len(lens) > 1:
            raise ValueError(
                f"RowOffsets: the lists of {column!r} differ in length ({sorted(lens)[:4]}): "
                "a neighbour row's value needs one shape"
            )
        v = np.stack([np.asarray(x) for x in v]) if len(v) else v.astype(np.float32)
    order, positions, groups = logical_order(ds, spec)
    # Stored in logical order: the anchor is the index.
    if np.array_equal(order, np.arange(len(order))):
        return Offsets(v, spec.deltas, groups, key=key, out=out or column)
    return Offsets(v[order], spec.deltas, groups, key=key, out=out or column, positions=positions)


def group_units(ds: Dataset | Pack, clips: Clips, column: str, box: str | None = None) -> ClipUnits:
    """The image engine's clip units of `Clips(group=)` over frame rows.

    One unit per run of consecutive rows that share a `group` value, its box the `box`
    (`CropBox`) of the run's first row, or the whole stored image of `column` without one.

    Raises:
        ValueError: A named column is missing."""
    import forebay
    from forebay import _forebay
    from forebay._clips import ClipUnits

    assert clips.group is not None
    attrs = forebay.attributes(ds)
    if clips.group not in attrs:
        raise ValueError(f"Clips(group={clips.group!r}): the dataset has no such column")
    col = attrs[clips.group]
    g = np.asarray(np.ma.getdata(col))
    # (a row with no group value, null or NaN, is in no unit)
    valid = ~np.ma.getmaskarray(col) & ~(
        np.isnan(g) if g.dtype.kind == "f" else np.zeros(len(g), bool)
    )
    edge = (
        np.r_[True, (g[1:] != g[:-1]) | (valid[1:] != valid[:-1])] if len(g) else np.zeros(0, bool)
    )
    first = np.flatnonzero(edge)
    counts = np.diff(np.r_[first, len(g)])
    keep = valid[first] if len(first) else np.zeros(0, bool)
    starts, counts = first[keep], counts[keep]
    boxes: list[Box] | None = None
    if box is not None:
        boxes = _boxes(attrs, box, starts, "the dataset")
    else:
        wh = _forebay.size_columns(column, list(attrs.keys()))
        if wh is not None:
            # The largest frame of the run: a frame indexing could not read is 0 x 0.
            w, h = (np.maximum.reduceat(np.asarray(attrs[c], float), first)[keep] for c in wh)
            boxes = [(0.0, 0.0, float(x), float(y)) for x, y in zip(w, h)]
    return ClipUnits(first=starts, rows=counts, box=boxes)


def tile_units(units: ClipUnits, tile: Tile) -> ClipUnits:
    """`units` (runs of frame rows) cut into windows of `tile.frames` rows.

    As `Clips(group=, tile=Tile(frames=))`. Windows start every `tile.stride` rows (back to back
    without one); a remainder of at least `tile.min_tail` rows (half a window without one) gets a
    last window that ends at the run's end, and a run shorter than a window is one window. Each
    window keeps its run's box."""
    from forebay._clips import _NO_BOX, ClipUnits

    assert tile.frames is not None
    w = int(tile.frames)
    stride = int(tile.stride) if tile.stride is not None else w
    tail = float(tile.min_tail) if tile.min_tail is not None else w / 2
    first: list[int] = []
    rows: list[int] = []
    box: list[tuple[float, float, float, float]] = []
    known = units.box is not None
    for f, n, b in zip(units.first, units.rows, units.box or [_NO_BOX] * len(units)):
        if n <= w:
            starts = [0]
        else:
            full = (n - w) // stride + 1
            starts = [j * stride for j in range(full)]
            covered = (full - 1) * stride + w
            if n > covered and n - covered >= tail:
                starts.append(n - w)
        for s0 in starts:
            first.append(f + s0)
            rows.append(min(w, n - s0))
            box.append(b)
    return ClipUnits(first=first, rows=rows, box=box if known else None)


def rows_at(ds: Dataset | Pack, at: RowAt, rows: Sequence[int]) -> list[int]:
    """The rows `at` names on each of `rows` (`Tensor(rows=forebay.RowAt(column))`).

    Raises:
        ValueError: The column is missing, is not integers, has no value on one of `rows`, or names
            a row outside the dataset."""
    import forebay

    attrs = forebay.attributes(ds)
    if at.column not in attrs:
        raise ValueError(f"RowAt({at.column!r}): the dataset has no such column")
    col = attrs[at.column]
    v = np.asarray(np.ma.getdata(col))
    missing = np.ma.getmaskarray(col) | (np.isnan(v) if v.dtype.kind == "f" else False)
    whole = v.dtype.kind in "iu" or (
        v.dtype.kind == "f" and bool((np.where(missing, 0, v) % 1 == 0).all())
    )
    if not whole:
        raise ValueError(f"RowAt({at.column!r}): a column of row numbers (integers), not {v.dtype}")
    idx = np.asarray(rows, np.int64)
    missing = np.broadcast_to(missing, v.shape)[idx]
    got = np.where(missing, -1, v[idx]).astype(np.int64)
    bad = np.flatnonzero(missing | (got < 0) | (got >= len(v)))
    if len(bad):
        r = int(idx[bad[0]])
        raise ValueError(
            f"RowAt({at.column!r}): row {r} names "
            f"{'no row' if missing[bad[0]] else int(got[bad[0]])} "
            f"(the dataset has {len(v)} rows)"
        )
    out: list[int] = got.tolist()
    return out


__all__: Sequence[str] = (
    "unit_table",
    "clip_units",
    "group_units",
    "tile_units",
    "rows_at",
    "logical_order",
    "row_offsets",
    "box_columns",
    "CenterView",
    "ThreeViews",
    "Rows",
    "Clips",
    "RowOffsets",
)
