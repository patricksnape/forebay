"""Binding a pipeline's sources to its plan: `forebay.Pipeline(plan, *sources)`.

Each source is checked against the plan's unit (a source that cannot read it raises, naming the
`units=` it needs), and the plan's unit and batching are compiled with the sources into the engines'
configuration: a video engine's unit table, an image engine's clip units, the audio engine's spans
and buckets, the box engine's boxes and centres, the token engine's windows, or a media plan over
image and video rows. Nothing here reads data beyond the manifest.
"""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from forebay._paths import path_str
from forebay.options import (
    Align,
    Codec,
    Crop,
    On,
    DType,
    Interpolation,
    Last,
    VALUES,
    Role,
    VideoCrop,
)
from forebay.sources import (
    SOURCES,
    Audio,
    Bytes,
    Fields,
    Image,
    Python,
    Tensor,
    Text,
    Tokens,
    Video,
    draw_salt,
    keys,
    random_groups,
)
from forebay.sizing import CropBox
from forebay.units import (
    Anywhere,
    Even,
    Keyframe,
    RowTime,
    BucketMetric,
    Budget,
    Buckets,
    ByClass,
    Clips,
    Foreground,
    Grid,
    Patches,
    Point,
    RandomRows,
    RandomSize,
    Rows,
    Spans,
    TokenWindows,
)

if TYPE_CHECKING:
    from forebay import Pipeline, Plan
    from forebay.kinds import Kind

#: The units each source reads, for the bind check's message.
READS: dict[type, tuple[type, ...]] = {
    Image: (Rows, RandomRows, Clips, Patches),
    Video: (Clips,),
    Audio: (Rows, Spans),
    Tokens: (TokenWindows,),
    Text: (Rows, Clips, Spans, Patches),
    Tensor: (Rows, RandomRows, Clips, Spans, Patches),
    Fields: (Rows, RandomRows, Clips, Spans, Patches, TokenWindows),
    Bytes: (Rows, Spans, Patches),
    Python: (Rows,),
}

#: What each unit's message suggests, by the first unit a source reads.
_SUGGEST: dict[type, str] = {
    Rows: "forebay.Rows()",
    Clips: "forebay.Clips(frames=16)",
    Spans: "forebay.Spans(seconds=4.0)",
    Patches: "forebay.Patches((96, 96, 96))",
    TokenWindows: "forebay.TokenWindows(1024)",
}


def _unit_repr(u: Any) -> str:
    if isinstance(u, TokenWindows):
        return f"TokenWindows({u.n})"
    if isinstance(u, Patches):
        return f"Patches({u.size})"
    if isinstance(u, RandomRows):
        return f"RandomRows({u.group!r})"
    return f"{type(u).__name__}()" if u == type(u)() else repr(u)


def _name(s: Any) -> str:
    col = getattr(s, "column", None)
    if isinstance(s, (Fields, Bytes)):
        col = s.names[0] if isinstance(s, Fields) else s.columns[0]
    return (
        f"forebay.{type(s).__name__}({col!r})"
        if isinstance(col, str)
        else f"forebay.{type(s).__name__}()"
    )


def check(plan: Plan, sources: Sequence[Any]) -> None:
    """Raise unless every source can read the plan's unit, and no column is read twice.

    Raises:
        TypeError: A source is not a forebay source.
        ValueError: A source does not read the plan's unit, two sources read one column, or two
            deliver one batch key."""
    u = plan.units
    seen: dict[str, str] = {}
    named: dict[str, str] = {}
    by_decoders: set[str] = set()
    images_of: dict[str, Image] = {}
    for s in sources:
        if not isinstance(s, SOURCES):
            raise TypeError(
                f"forebay.Pipeline(plan, *sources): {type(s).__name__} is not a source "
                "(forebay.Image, Video, Audio, Tokens, Text, Tensor, Fields, Bytes or Python)"
            )
        reads = READS[type(s)]
        if not isinstance(u, reads):
            want = _SUGGEST[reads[0]]
            if isinstance(s, Audio) and isinstance(u, Clips):
                raise ValueError(
                    f"Pipeline: {_name(s)} reads Rows or Spans; a clip's audio is the video's: use "
                    "forebay.Video(audio=forebay.ClipAudio())"
                )
            raise ValueError(
                f"Pipeline: {_name(s)} reads {' or '.join(t.__name__ for t in reads)}, but the "
                f"plan's units are {_unit_repr(u)}: use Plan(units={want})"
            )
        if (
            isinstance(s, Tensor)
            and s.rows is not None
            and not (isinstance(u, Clips) and u.group is not None)
        ):
            raise ValueError(
                f"Pipeline: {_name(s)} with rows=forebay.RowAt(...) reads the tensor of a clip of "
                "frame rows at the row its window's first row names: "
                "Plan(units=forebay.Clips(group=...))"
            )
        if isinstance(s, Text) and isinstance(u, Clips) and u.group is not None:
            raise ValueError(
                f"Pipeline: {_name(s)} reads one text per sample: clips of frames stored as rows "
                "have a row per frame (read the text of a clip's video row with Clips over a "
                "video column)"
            )
        for k in keys(s):
            if k in named:
                raise ValueError(
                    f"Pipeline: {named[k]} and {_name(s)} both deliver batch key {k!r}: give one "
                    "of them a name= of its own"
                )
            named[k] = _name(s)
        cols: tuple[str, ...]
        if isinstance(s, Fields):
            cols = s.names
        elif isinstance(s, Bytes):
            cols = s.columns
        elif isinstance(s, (Python, Text)):
            cols = ()
        elif isinstance(s, Tokens):
            cols = (u.column,) if isinstance(u, TokenWindows) else ()
        else:
            cols = (s.column,)
        # (several decoders may read one column, such as two streams of one file)
        decoded = isinstance(s, Tensor) and s.decoder is not None
        if decoded and isinstance(u, Spans) and u.seconds is not None and not _has_durations(plan):
            raise ValueError(
                f"Pipeline: {_name(s)} beside Spans(seconds=) covers the span the plan draws from "
                "each row's `duration` column, which this dataset does not have: index the audio "
                "again (forebay.index.files records it for local files), or give it as a column, "
                "in seconds"
            )
        for c in cols:
            if isinstance(s, Image):
                several = _several_images(plan, s)
                if several:
                    _check_several(plan, s)
                if c in images_of:
                    if not several:
                        _check_shared(plan, images_of[c], s)
                    continue
            if isinstance(s, Image):
                images_of[c] = s
            if c in seen and not (decoded and c in by_decoders):
                raise ValueError(f"Pipeline: {seen[c]} and {_name(s)} both read column {c!r}")
            seen[c] = _name(s)
            if decoded:
                by_decoders.add(c)
    images = {
        s.key
        for s in sources
        if isinstance(s, (Image, Video)) or (isinstance(s, Tensor) and s.role is Role.IMAGE)
    }
    followers = {
        s.key
        for s in sources
        if isinstance(s, (Image, Tensor)) and s.role not in (Role.IMAGE, Role.NONE)
    }
    for s in sources:
        if isinstance(s, (Image, Tensor)) and s.belongs_to is not None:
            ok = images if s.role is not Role.NONE else followers
            if s.belongs_to not in ok:
                what = "an image" if s.role is not Role.NONE else "a follower"
                raise ValueError(
                    f"Pipeline: {_name(s)} belongs_to={s.belongs_to!r}, which is not {what} of "
                    f"this pipeline (its {what.split()[1]}s: {sorted(ok) or 'none'})"
                )
            group = s.random_group if isinstance(s, Image) else None
            image = next((i for i in sources if i.key == s.belongs_to), None) if group else None
            if isinstance(image, Image) and image.random_group != group:
                raise ValueError(
                    f"Pipeline: {_name(s)} random_group={group!r}: a mask uses its image's random "
                    f"group (that of {s.belongs_to!r} is {image.random_group!r}): leave it out"
                )
    shared = {
        s.key: s.column
        for s in sources
        if isinstance(s, Image)
        and sum(isinstance(o, Image) and o.column == s.column for o in sources) > 1
    }
    for s in sources:
        read: tuple[str, ...] = s.names if isinstance(s, Fields) else ()
        if isinstance(s, (Image, Video, Tensor)):
            read = (s.column,)
        for c in read:
            if c in shared and not (isinstance(s, Image) and s.column == shared[c]):
                raise ValueError(
                    f"Pipeline: an image of column {shared[c]!r} is named {c!r}, which is also the "
                    f"column {_name(s)} reads: give the image another name="
                )
    if isinstance(plan.batching, Budget) and plan._last is Last.DROP:
        raise ValueError(
            "Plan(batching=forebay.Budget(...), last=forebay.Last.DROP): a budget's epoch ends "
            "carry into the next epoch (Last.WRAP) or are delivered as smaller batches "
            "(Last.PARTIAL)"
        )


#: The options of `Image` that decode a column, which the images of one column share.
_DECODING = (
    "format",
    "decompress",
    "jpeg",
    "jpeg_share",
    "resize_on",
    "dct_scaling",
    "pixels",
    "jpeg2000",
    "tiff",
)


def _several_images(plan: Plan, s: Image) -> bool:
    """Whether each row of the column `s` reads holds a conversation's images (`Codec.IMAGES`)."""
    k = _kinds(plan).get(s.column)
    if k is not None and k.codec is Codec.IMAGES:
        return True
    if s.select is not None:
        raise ValueError(
            f"Pipeline: {_name(s)} with select=forebay.Patches() reads the images of conversations "
            "(forebay.ingest.tokenize(column=forebay.ingest.Chat(images=...))), and the column "
            "holds others: cut patches of one image per row with Plan(units=forebay.Patches(...))"
        )
    return False


def _check_several(plan: Plan, s: Image) -> None:
    """Raise unless image `s`, which reads the images of conversations, is read as they can be.

    Raises:
        ValueError: The plan's units are not whole rows, or an option of `s` does not apply."""
    who = f"Pipeline: {_name(s)} reads the images of conversations"
    if plan.units != Rows() or isinstance(plan.batching, Buckets):
        raise ValueError(f"{who}, whole rows at a time: Plan(units=forebay.Rows()), no Buckets")
    plain = Image(s.column)
    for o in (*_DECODING, "role", "random_group"):
        if getattr(s, o) != getattr(plain, o):
            raise ValueError(f"{who}: {o}={getattr(s, o)!r} does not apply to them")


def _check_shared(plan: Plan, first: Image, s: Image) -> None:
    """Raise unless images `first` and `s`, which read one column, can share one decode of it.

    Raises:
        ValueError: They decode it differently, or in a way that makes one image."""
    who = f"Pipeline: several images read column {s.column!r}"
    for o in _DECODING:
        a, b = getattr(first, o), getattr(s, o)
        if a != b:
            raise ValueError(
                f"{who}, which is decoded once: {o}= differs ({a!r} for {first.key!r}, {b!r} for "
                f"{s.key!r})"
            )
    if first.role is not s.role:
        raise ValueError(f"{who}, as an image and as a mask: read the mask from its own column")
    for on, what in (
        (s.jpeg is not On.CPU, f"jpeg={s.jpeg!r}"),
        (s.jpeg2000 is On.GPU, "jpeg2000=forebay.On.GPU"),
        (s.tiff is On.GPU, "tiff=forebay.On.GPU"),
        (s.decompress is On.GPU, "decompress=forebay.On.GPU"),
        (plan.units != Rows(), f"Plan(units={_unit_repr(plan.units)})"),
        (isinstance(plan.batching, Buckets), "Plan(batching=forebay.Buckets(...))"),
    ):
        if on:
            raise ValueError(f"{who}: {what} makes one image of each, so read it with one Image")


def _columns(plan: Plan) -> tuple[str, ...] | None:
    """The columns of the plan's dataset, from its manifest's header (`None`: no manifest)."""
    from forebay import Dataset, SourceKind
    from forebay import _manifest as M

    ds = plan.dataset
    if not isinstance(ds, Dataset) or ds.kind is not SourceKind.MANIFEST:
        return None
    try:
        meta = M.read_meta(ds._root.rstrip("/") + "/_forebay", ds.endpoint)
    except Exception:  # noqa: BLE001
        # A manifest that cannot be read is reported by the engine that opens it.
        return None
    # (an array that a grid cuts into windows is in the recorded kinds alone)
    return (*meta["blob_columns"], *meta["scalar_columns"], *_kinds(plan))


def check_columns(pipe: Pipeline, plan: Plan, sources: Sequence[Any]) -> None:
    """Raise when a source names a column that the dataset does not have.

    Raises:
        ValueError: The dataset has no such column or annotation."""
    have = _columns(plan)
    if have is None:
        return
    for s in sources:
        if isinstance(s, Fields):
            cols = s.names
        elif isinstance(s, (Bytes, Python)):
            cols = tuple(s.columns or ())
        elif isinstance(s, Tokens):
            continue
        else:
            cols = (s.column,)
        for c in cols:
            if c in have:
                continue
            # (annotations and units add names; reading them is left to a name the header lacks)
            more = tuple((pipe._unit_attributes() or pipe._attributes()).keys())
            if c in more:
                continue
            names = sorted({*have, *more})
            close = difflib.get_close_matches(c, names, 1)
            raise ValueError(
                f"Pipeline: {_name(s)}: the dataset has no column {c!r}"
                + (f"; did you mean {close[0]!r}?" if close else "")
                + f" (it has {', '.join(names)})"
            )


def _has_durations(plan: Plan) -> bool:
    """Whether the plan's dataset has a `duration` column (spans are drawn from it)."""
    from forebay import attributes

    try:
        return "duration" in attributes(plan.dataset).keys()
    except Exception:  # noqa: BLE001
        return False


def _kinds(plan: Plan) -> dict[str, Kind]:
    from forebay import Dataset, SourceKind
    from forebay.kinds import kinds

    ds = plan.dataset
    if not isinstance(ds, Dataset) or ds.kind is not SourceKind.MANIFEST:
        return {}
    try:
        return kinds(ds)
    except Exception:  # noqa: BLE001
        # An unreadable manifest (a store without credentials) records no kinds.
        return {}


def nearest(
    widths: Any, heights: Any, sizes: Sequence[tuple[int, int]], metric: BucketMetric
) -> Any:
    """Each row's nearest size `(height, width)` by `metric`."""
    w = np.maximum(np.asarray(widths, float), 1)
    h = np.maximum(np.asarray(heights, float), 1)
    target = np.asarray([bw / bh for bh, bw in sizes])
    if metric is BucketMetric.LOG_ASPECT:
        return np.abs(np.log(w / h)[:, None] - np.log(target)[None, :]).argmin(1)
    d = np.abs((w / h)[:, None] - target[None, :])
    # (the narrower of equals: among the nearest, the smallest width over height)
    best = d.min(1, keepdims=True)
    cand = np.where(np.isclose(d, best, rtol=0, atol=1e-12), target[None, :], np.inf)
    return cand.argmin(1)


def _bucket_of(pipe: Pipeline, b: Buckets, column: str) -> Any:
    """`Buckets(of=)` for the engines.

    The given assignment, or the nearest sizes by a metric the engine lacks."""
    if b.of is not None or b.metric is BucketMetric.LOG_ASPECT:
        return b.of
    from forebay import _forebay

    attrs = pipe._attributes()
    names = _forebay.size_columns(column, list(attrs.keys()))
    if names is None:
        raise ValueError(
            f"Buckets: the dataset records no sizes of column {column!r} (width / height); give of="
        )
    return nearest(attrs[names[0]], attrs[names[1]], b.spatial, b.metric).tolist()


def video_units(plan: Plan, clips: Clips, box: str | None = None) -> Any:
    """The video engine's units of `clips`.

    A unit table, segments, annotated spans, time windows, or None (one unit per row)."""
    from forebay import Dataset, _Segments, _UnitTable, _units
    from forebay.spec import Intervals, TimeWindows

    ds = plan.dataset
    if isinstance(clips.at, Grid):
        if not isinstance(ds, Dataset):
            raise ValueError(
                "Clips(at=forebay.Grid()): a forebay.Dataset of videos (its manifest's frames and "
                "fps)"
            )
        table = _UnitTable.chunks(ds, clips.tiers[0])
        return table if box is None else replace(table, box=_units.row_boxes(ds, box, table.video))
    if isinstance(clips.at, RowTime):
        return _units.unit_table(ds, clips, box)
    if clips.tile is not None:
        if box is not None:
            raise ValueError("CropBox: clips of Clips(tile=) of videos are not cropped to boxes")
        t = clips.tile
        # Clips: a video's windows are in seconds.
        assert t.seconds is not None
        if clips.within is None:
            return _Segments(t.seconds, t.stride, t.min_tail)
        return TimeWindows(t.seconds, t.stride, clips.within, t.min_tail)
    simple = (
        clips.per_row == 1
        and not isinstance(clips.at, Even)
        and box is None
        and clips.views is None
    )
    if clips.within is not None and simple:
        return Intervals(clips.within)
    if clips.within is not None or not simple:
        return _units.unit_table(ds, clips, box)
    return None


def _video(p: Pipeline, plan: Plan, src: Video, first: bool, sources: Sequence[Any]) -> Pipeline:
    clips = plan.units
    assert isinstance(clips, Clips)
    b = plan.batching
    buckets = bucket_of = None
    if first and isinstance(b, Buckets):
        if b.sizes is None:
            raise ValueError(
                "Plan(batching=forebay.Buckets(seconds=)) buckets audio; clips take sizes="
            )
        buckets = b.sizes
        bucket_of = _bucket_of(p, b, b.column or src.column)
    units = p._units
    crop: Any = VideoCrop.UNITS if getattr(units, "box", None) is not None else None
    align = Align.KEYFRAME if isinstance(clips.at, Keyframe) else Align.RANDOM
    p = p._add_video(
        frames=clips.tiers[0],
        stride=clips.stride,
        fps=clips.fps,
        align=align,
        short=clips.short,
        buckets=buckets,
        bucket_of=bucket_of,
        manifest=None if src.manifest_path is None else path_str(src.manifest_path),
        decode=src.decode,
        crop=crop,
        offsets=clips.offsets,
        spread=clips.spread,
        whole=clips.whole or isinstance(clips.at, Grid),
        column=src.column,
    )
    if src.audio is not None:
        if not first:
            raise ValueError(
                f"Pipeline: {_name(src)}: a clip's audio is read with the first camera's video"
            )
        a = src.audio
        p = p._add_audio(rate=a.rate, mono=a.mono, seconds=a.seconds)
    return p


def _image_clips(
    p: Pipeline, plan: Plan, src: Image, sources: Sequence[Any], box: CropBox | None
) -> Any:
    """The image engine's clips of the plan's unit, or None (one whole image per row)."""
    from forebay import _units
    from forebay._clips import ClipExtra, FrameClips

    u = plan.units
    name, jitter = (None, (0.0, 0.0)) if box is None else (box.box, box.jitter)
    if isinstance(u, RandomRows):
        return None
    if isinstance(u, Rows):
        if box is None and u.within is None:
            return None
        units = _units.clip_units(plan.dataset, u, name, src.column)
        return FrameClips(1, units, jitter=jitter)
    if isinstance(u, Patches):
        return None
    assert isinstance(u, Clips)
    if u.group is None:
        raise ValueError(
            f"Pipeline: {_name(src)} reads clips of frames stored as image rows: give "
            "Clips(group=) (the column naming each row's video or track)"
        )
    extra = None
    extra_of: Tensor | None = None
    kinds = _kinds(plan)
    for t in sources:
        if isinstance(t, Tensor):
            k = kinds.get(t.column)
            codec = (
                k.codec
                if k is not None and k.codec in (Codec.RAW, Codec.SHUFFLE_ZSTD, Codec.FBZC)
                else Codec.RAW
            )
            dtype = t.dtype or (k.dtype if k is not None else None)
            shape = t.shape or (k.shape if k is not None else None)
            if dtype is None or shape is None or None in shape:
                raise ValueError(
                    f"Pipeline: {_name(t)} beside clips of frames: give dtype= and shape= (the "
                    "column records none)"
                )
            if extra is not None:
                raise ValueError("Pipeline: clips of frames deliver one tensor column per clip")
            extra = ClipExtra(t.column, dtype, tuple(int(x) for x in shape if x is not None), codec)
            extra_of = t
    units = _units.group_units(plan.dataset, u, src.column, name)
    if u.tile is not None:
        units = _units.tile_units(units, u.tile)
    if extra_of is not None and extra_of.rows is not None:
        units = replace(
            units, extra_row=tuple(_units.rows_at(plan.dataset, extra_of.rows, units.first))
        )
    return FrameClips(
        u.tiers[0],
        units,
        jitter=jitter,
        extra=extra,
        window_stride=u.tiers[0] if isinstance(u.at, Grid) else None,
    )


def boxed(p: Pipeline, box: CropBox, keys: Sequence[str]) -> Pipeline:
    """`p` with the images or clips `keys` (as the engines name them) cropped to `box`.

    Raises:
        ValueError: The plan's units have no box, `keys` leaves out an image or camera that shares
            them, or a chain sized the images already."""
    from forebay import _units
    from forebay.keys import VideoKey

    plan, u, sources = p.plan, p.plan.units, p._sources
    who = f"transform: CropBox({box.box!r})"
    images = [s for s in sources if isinstance(s, Image)]
    videos = [*([p._video] if p._video is not None else []), *p._more_videos]
    lanes = [*([p._image] if p._image is not None else []), *p._more_images]
    if (
        not isinstance(u, (Rows, Clips))
        or (isinstance(u, Clips) and u.views is not None)
        or is_media(plan)
        or any(_several_images(plan, s) for s in images)
    ):
        raise ValueError(
            f"{who} crops one box of each row, region or clip: Plan(units=) of forebay.Rows(...) "
            f"or of forebay.Clips(...) without views= or tiers (this plan's are {_unit_repr(u)})"
        )
    have = [m.key for m in lanes] + [
        v.column if p._more_videos else VideoKey.VIDEO.value for v in videos
    ]
    left = [p._key_of(k) for k in have if k not in keys]
    if not have or left:
        raise ValueError(
            f"{who} crops every image and clip of a sample: "
            + (f"name {left} in columns= too" if left else "this pipeline reads none")
        )
    if any(m.sized for m in lanes) or any(v.sized for v in videos):
        raise ValueError(f"{who} opens the first chain that sizes the images")
    if any(m.name for m in lanes):
        raise ValueError(f"{who}: several images read one column, which is decoded once and whole")
    if videos:
        assert isinstance(u, Clips)
        cut = [replace(v, crop=VideoCrop.UNITS, crop_jitter=box.jitter) for v in videos]
        p = replace(
            p, _units=video_units(plan, u, box.box), _video=cut[0], _more_videos=tuple(cut[1:])
        )
    for i, s in enumerate(images):
        p = _image(p, plan, s, i == 0, sources, box)
    return p


def _patched(p: Pipeline, u: Patches, sources: Sequence[Any]) -> Pipeline:
    """`p` with its images cut to the plan's patches, and their targets moved with them.

    Raises:
        ValueError: As `_units.image_patches`, or several images read one column."""
    from forebay import _units

    images = [s for s in sources if isinstance(s, Image)]
    columns = [s.column for s in images]
    twice = next((c for c in columns if columns.count(c) > 1), None)
    if twice is not None:
        raise ValueError(
            f"Pipeline: Plan(units=forebay.Patches(...)) cuts one patch of each image, and several "
            f"images read column {twice!r}"
        )
    grid = isinstance(u.at, Grid)
    uses = [_units.image_patches(p, u, im.column) for im in images]
    other = next((im for im, n in zip(images, uses) if not np.array_equal(n, uses[0])), None)
    if other is not None:
        raise ValueError(
            f"Pipeline: columns {images[0].column!r} and {other.column!r} hold images of different "
            "sizes, and one grid of patches cuts both"
        )
    given: dict[str, Any] = {
        "size": u.image(),
        "crop": Crop.GRID if grid else Crop.PATCH,
        "crop_resize": _units.grid_steps(u) if grid else None,
        "at": u.at if isinstance(u.at, Point) else None,
        "sized": True,
        "sized_by": "Patches",
    }

    def cut(im: Any) -> Any:
        by = Interpolation.NEAREST if im.mask else im.interpolation
        return replace(im, interpolation=by, **given)

    p = replace(
        p,
        _image=cut(p._image),
        _more_images=tuple(cut(m) for m in p._more_images),
        _box_uses=uses[0],
    )
    targets = {d.column: d.role for d in p._declarations()}
    return p._following({c: r for c, r in targets.items() if isinstance(r, Role)})


def _image(
    p: Pipeline,
    plan: Plan,
    src: Image,
    first: bool,
    sources: Sequence[Any],
    box: CropBox | None = None,
) -> Pipeline:
    from forebay import _decode
    from forebay._decode import Decoder

    if _several_images(plan, src):
        # (one decode of the column makes every output its images ask for)
        lane = next((d for d in p._decoders if d.name == src.column), None)
        options = {} if lane is None else dict(lane.decoder.options)
        if src.select is not None:
            if "patches" in options:
                raise ValueError(
                    f"Pipeline: {_name(src)}: two images with select=forebay.Patches() deliver the "
                    "same patches"
                )
            options["patches"] = src.key
        else:
            options[_decode.whole_option(src.key)] = _decode.UNSIZED
        return p._add_lane(Decoder(_decode.CHAT_IMAGES, options, column=src.column))
    b = plan.batching
    buckets = bucket_of = None
    if first and isinstance(b, Buckets):
        if b.sizes is None or any(len(s) != 2 for s in b.sizes):
            raise ValueError(
                "Plan(batching=forebay.Buckets(...)) of images: sizes= of (height, width)"
            )
        buckets = b.sizes
        bucket_of = _bucket_of(p, b, b.column or src.column)
    if isinstance(b, RandomSize):
        buckets = b.sizes
    clips = _image_clips(p, plan, src, sources, box)
    shared = sum(isinstance(s, Image) and s.column == src.column for s in sources) > 1
    p = p._add_image(
        column=src.column,
        format=src.format,
        decompress=src.decompress,
        jpeg=src.jpeg,
        jpeg_share=src.jpeg_share,
        resize_on=src.resize_on,
        dct_scaling=src.dct_scaling,
        clips=clips,
        buckets=buckets,
        bucket_of=bucket_of,
        pixels=src.pixels,
        mask=src.role in VALUES,
        jpeg2000=src.jpeg2000,
        tiff=src.tiff,
        name=src.key if shared else "",
        salt=draw_salt(random_groups(sources).get(src.key)),
    )
    if isinstance(plan.units, Rows) and clips is not None:
        im = p._image if p._image is not None and p._image.column == src.column else None
        if im is not None:
            p = replace(p, _image=replace(im, one_frame=True))
        else:
            p = replace(
                p,
                _more_images=tuple(
                    replace(m, one_frame=True) if m.column == src.column else m
                    for m in p._more_images
                ),
            )
    return p


def _audio(p: Pipeline, plan: Plan, src: Audio) -> Pipeline:
    u = plan.units
    spans = u if isinstance(u, Spans) else Spans()
    b = plan.batching
    buckets = None
    budget = None
    if isinstance(b, Buckets):
        if b.seconds is None:
            raise ValueError(
                "Plan(batching=forebay.Buckets(sizes=)) buckets images or clips; audio takes "
                "seconds="
            )
        buckets = b.seconds
    elif isinstance(b, Budget):
        budget = b
        buckets = b.buckets
    return p._add_audio(
        rate=src.rate,
        mono=src.mono,
        seconds=spans.seconds,
        max_seconds=spans.max_seconds,
        buckets=buckets,
        column=src.column,
        budget=budget,
    )


def _tensor_kind(plan: Plan, t: Tensor) -> Kind | None:
    return _kinds(plan).get(t.column)


def _tensor(p: Pipeline, plan: Plan, t: Tensor, has_video: bool) -> Pipeline:
    from forebay._decode import Decoder  # noqa: F401

    if t.decoder is not None:
        return p._add_lane(replace(t.decoder, column=t.column), key=t.key)
    k = _tensor_kind(plan, t)
    if _is_list(plan, t.column):
        return _list_tensor(p, t, k)
    u = plan.units
    if isinstance(u, Clips):
        if not has_video:
            # Frames stored as rows: the clip's tensor column (`_image_clips`).
            return p
        clip_dtype = t.dtype or (k.dtype if k is not None else None) or DType.FLOAT32
        kshape = k.shape if k is not None else None
        clip_shape = (
            t.shape
            if t.shape is not None
            else (kshape[1:] if kshape is not None and t.rate is not None else kshape)
        )
        if t.pad is not None and clip_shape is not None and t.rate is None:
            clip_shape = (
                (int(t.pad), *clip_shape[1:])
                if clip_shape and clip_shape[0] is None
                else clip_shape
            )
        if clip_shape is None or None in clip_shape:
            raise ValueError(
                f"Pipeline: {_name(t)} beside clips: give shape= (one row's, with rate=, or one "
                "item's)"
            )
        return p._add_tensor(
            t.column,
            dtype=clip_dtype,
            shape=[int(x) for x in clip_shape if x is not None],
            rate=t.rate,
            seconds=t.seconds,
            decompress=t.decompress,
        )
    if k is not None and k.codec in (Codec.VOLUME, Codec.ZARR):
        # (a chunked array: the box engine cuts a box or window of it per sample)
        if k.codec is Codec.ZARR:
            if not plan.__dict__.get("_grid"):
                raise ValueError(
                    f"Pipeline: {_name(t)} is a Zarr array, read window by window: use Plan(units="
                    "forebay.Patches((...), at=forebay.Grid()))"
                )
            if p._windowed() is None:
                p = p._add_windows()
            return p._add_tensor(
                t.column,
                dtype=t.dtype or k.dtype or DType.FLOAT32,
                shape=[int(x) for x in (t.shape or k.shape or ()) if x is not None],
            )
        if not isinstance(u, Patches):
            raise ValueError(
                f"Pipeline: {_name(t)} is a chunked volume, read patch by patch: use Plan(units="
                "forebay.Patches((96, 96, 96)))"
            )
        if t.column == "image":
            return p
        return p._add_tensor(
            t.column, dtype=t.dtype or k.dtype or DType.UINT8, shape=list(u.volume())
        )
    if k is not None and k.shape is not None and None in k.shape[1:] and t.shape is None:
        raise ValueError(
            f"Pipeline: {_name(t)} varies past its first axis {k.shape}: batches of one shape need "
            "a plan that keys samples by shape (Plan(units=forebay.Clips(frames=(...)), "
            "batching=forebay.Buckets(batch=)))"
        )
    ragged = k is not None and k.shape is not None and len(k.shape) > 0 and k.shape[0] is None
    if (k is not None and k.codec is Codec.NPY) or (ragged and t.pad is None and t.shape is None):
        return p._add_lane(Decoder("npy", column=t.column))
    dtype = t.dtype or (k.dtype if k is not None else None)
    shape: Any = t.shape if t.shape is not None else (k.shape if k is not None else None)
    if dtype is None or shape is None:
        raise ValueError(
            f"Pipeline: {_name(t)}: the column records no dtype and shape (its Kind): give dtype= "
            "and shape="
        )
    if t.pad is not None:
        shape = (int(t.pad), *shape[1:]) if shape and shape[0] is None else (int(t.pad), *shape)
    if None in shape:
        raise ValueError(
            f"Pipeline: {_name(t)}: shape {tuple(shape)} varies; give pad= to deliver it padded"
        )
    return p._add_tensor(
        t.column,
        dtype=dtype,
        shape=[int(x) for x in shape],
        ragged=t.pad is not None,
        decompress=t.decompress,
    )


def _is_list(plan: Plan, column: str) -> bool:
    """Whether `column` holds lists of numbers in the manifest's own table, not in files."""
    from forebay import Dataset, SourceKind
    from forebay.annotations import _manifest_scalars
    from forebay import _manifest as M

    ds = plan.dataset
    if not isinstance(ds, Dataset) or ds.kind is not SourceKind.MANIFEST:
        return False
    try:
        meta = M.read_meta(ds._root.rstrip("/") + "/_forebay", ds.endpoint)
    except Exception:  # noqa: BLE001
        # As in `_kinds`: a manifest that cannot be read records nothing.
        return False
    if column not in meta["scalar_columns"] or column in meta["text_columns"]:
        return False
    col = _manifest_scalars(ds, text=False).get(column)
    return isinstance(col, np.ndarray) and col.dtype == object


#: The numbers of one point or box.
_COORDS = {Role.POINTS: 2, Role.POINTS_INDEX: 2, Role.BOXES: 4}


def _list_tensor(p: Pipeline, t: Tensor, k: Kind | None) -> Pipeline:
    """A list column of the table read as an array of rows, delivered with the fields.

    Raises:
        ValueError: An option only reads arrays in files, or points or boxes without `pad`."""
    from forebay import _ListColumn

    unread = [o for o in ("rate", "seconds", "intensity", "rows") if getattr(t, o) is not None]
    if unread or t.sizes:
        raise ValueError(
            f"Pipeline: {_name(t)}: {(unread or ['sizes'])[0]}= reads arrays stored in files, and "
            f"{t.column!r} is a list column of the table"
        )
    if t.role in _COORDS and t.pad is None:
        raise ValueError(
            f"Pipeline: {_name(t)}: give pad=, the most rows of a sample: the transforms move "
            "points and boxes padded to one shape"
        )
    if t.shape is not None:
        row = tuple(int(x) for x in t.shape[1:] if x is not None)
    elif k is not None and k.shape is not None:
        row = tuple(int(x) for x in k.shape[1:] if x is not None)
    else:
        row = (_COORDS[t.role],) if t.role in _COORDS else ()
    # Without a dtype, the column's own; points and boxes are moved as float32.
    dtype = t.dtype or (DType.FLOAT32 if t.role in _COORDS else None)
    if dtype is None:
        dtype = DType(_manifest_list_dtype(p.plan, t.column))
    p = p._add_fields(t.column)
    return replace(p, _lists=(*p._lists, _ListColumn(t.column, dtype.value, row, t.pad)))


def _manifest_list_dtype(plan: Plan, column: str) -> str:
    """The dtype `Fields` delivers a list column in."""
    from forebay import _WIDER
    from forebay.annotations import _manifest_scalars

    held = [x.dtype for x in _manifest_scalars(plan.dataset, text=False)[column] if x.size]
    name = np.result_type(*held).name if held else "int64"
    return _WIDER.get(name, name)


def _volume_patches(p: Pipeline, plan: Plan, sources: Sequence[Any]) -> Pipeline:
    u = plan.units
    assert isinstance(u, Patches)
    arrays = [
        t
        for t in sources
        if isinstance(t, Tensor)
        and (k := _tensor_kind(plan, t)) is not None
        and k.codec is Codec.VOLUME
    ]
    if not arrays:
        raise ValueError(
            "Pipeline: Plan(units=forebay.Patches(...)) cuts images (forebay.Image), a Zarr array "
            "(forebay.index.zarr) or a volume dataset's arrays: read volumes with "
            "forebay.Tensor('image') (and forebay.Tensor('label', role=forebay.Role.MASK, "
            "belongs_to='image'))"
        )
    main = next((t for t in arrays if t.column == "image"), arrays[0])
    c = u.at
    if isinstance(c, Grid):
        raise ValueError(
            "Pipeline: Patches(at=forebay.Grid()) cuts images and Zarr arrays; patches of volumes "
            "are random: at=forebay.Anywhere(), forebay.Foreground(...) or forebay.ByClass(...)"
        )
    pos = neg = 1.0
    ratios = None
    uniform = isinstance(c, Anywhere)
    if isinstance(c, Foreground):
        pos, neg = c.fraction, 1.0 - c.fraction
    elif isinstance(c, ByClass):
        ratios = list(c.weights)
    return p._add_patches(
        size=u.volume(),
        samples=u.per_row,
        pos=pos,
        neg=neg,
        ratios=ratios,
        pad_value=main.pad_value,
        intensity=main.intensity,
        decompress=main.decompress,
        uniform=uniform,
    )


def _tokens(p: Pipeline, plan: Plan, src: Tokens) -> Pipeline:
    u = plan.units
    assert isinstance(u, TokenWindows)
    return p._add_tokens(
        int(u.n),
        column=u.column,
        documents=src.documents,
        fim=src.fim,
        loss_mask=src.loss_mask,
        packing=u.packing,
        dtype=src.dtype,
        document_order=u.order,
    )


def _media(pipe: Pipeline, plan: Plan, sources: Sequence[Any]) -> Pipeline:
    from forebay import _media

    u = plan.units
    b = plan.batching
    if not isinstance(u, Clips) or not isinstance(b, Buckets) or b.batch is None:
        raise ValueError(
            "Plan(units=forebay.Clips(frames=(...))): frame-count tiers batch each key at its own "
            "size: give batching=forebay.Buckets(sizes=[...], batch={(frames, height, width): n, "
            "...})"
        )
    mp = media_plan(plan)
    image = next((s.column for s in sources if isinstance(s, Image)), None)
    video = next((s.column for s in sources if isinstance(s, Video)), None)
    tensors = [_media_tensor(plan, t) for t in sources if isinstance(t, Tensor)]
    for s in sources:
        if not isinstance(s, (Image, Video, Tensor, Fields)):
            raise ValueError(
                f"Pipeline: {_name(s)} does not read a media plan's samples (Image, Video, Tensor)"
            )
        if isinstance(s, Image) and s.name is not None:
            raise ValueError(
                f"Pipeline: {_name(s)} under a media plan: an image row is a one-frame clip, "
                "delivered under the Video's name (forebay.Video(name=)), not a name of its own"
            )
    out = _media.pipeline(mp, image=image, video=video, tensors=tensors)
    fields = [n for s in sources if isinstance(s, Fields) for n in s.names]
    if fields:
        raise ValueError(
            "Pipeline: a media plan's batches carry no Fields yet; read them by batch['row'] in a "
            ".map"
        )
    out = replace(out, _sources=tuple(sources), _start_step=pipe._start_step)
    return replace(out, _names=names(out, sources))


def _media_tensor(plan: Plan, t: Tensor) -> Any:
    """A media plan's tensor spec of `t`.

    Its dtype and shape come from the column's `Kind` unless given, each varying axis sized by the
    writer's length column (`forebay.keys.dim_of`) unless `sizes=` names others."""
    from forebay import _media
    from forebay.keys import dim_of

    k = _tensor_kind(plan, t)
    dtype = t.dtype if t.dtype is not None else k.dtype if k is not None else None
    shape = t.shape if t.shape is not None else k.shape if k is not None else None
    if dtype is None or shape is None:
        raise ValueError(
            f"Pipeline: {_name(t)} under a media plan: the column records no dtype and shape (its "
            "Kind): give dtype= and shape= (None on each axis that varies, with sizes= naming the "
            "columns that size them)"
        )
    if t.pad is not None:
        if t.sizes or None in shape[1:]:
            raise ValueError(
                f"Pipeline: {_name(t)} with pad=: a padded column's shape does not vary"
            )
        shape = (int(t.pad), *shape[1:]) if shape[0] is None else shape
        return _media.Tensor(t.column, dtype, shape, ragged=True, decompress=t.decompress)
    sizes = t.sizes or tuple(dim_of(t.column, a) for a, n in enumerate(shape) if n is None)
    return _media.Tensor(t.column, dtype, shape, sizes=sizes, decompress=t.decompress)


def media_plan(plan: Plan) -> Any:
    """The media plan of frame-count tiers (`Clips(frames=(...))` with `Buckets(batch=)`)."""
    from forebay import _media

    got = plan.__dict__.get("_media_plan")
    if got is None:
        u, b = plan.units, plan.batching
        assert isinstance(u, Clips) and isinstance(b, Buckets) and b.batch is not None
        got = _media.MediaPlan(plan, u, b, size_column=b.column or u.column)
        object.__setattr__(plan, "_media_plan", got)
    return got


def is_media(plan: Plan) -> bool:
    """Whether the plan is a media plan: frame-count tiers, or per-key batch sizes."""
    u, b = plan.units, plan.batching
    return (isinstance(u, Clips) and u.tiered) or (isinstance(b, Buckets) and b.batch is not None)


def bind(pipe: Pipeline, sources: Sequence[Any]) -> Pipeline:
    """`pipe` (a pipeline of its plan alone) reading `sources` at the plan's addresses.

    Raises:
        TypeError: A source is not a forebay source.
        ValueError: A source cannot read the plan's unit, or the sources cannot be combined."""
    from forebay import _sets, _units, _windows

    plan = pipe.plan
    check(plan, sources)
    if is_media(plan):
        return _media(pipe, plan, sources)
    array = _windows.array_name(plan.dataset) if isinstance(plan.units, Patches) else None
    if array is not None:
        # (the windows: a dataset of one row per window beside the array's index, the engine's rows)
        assert isinstance(plan.units, Patches)
        if not any(isinstance(s, Tensor) and s.column == array for s in sources):
            raise ValueError(
                "Pipeline: Plan(units=forebay.Patches(...)) reads windows of the array "
                f"{array!r}: "
                f"give forebay.Tensor({array!r})"
            )
        windows = _windows.grid_index(plan.dataset, plan.units)
        plan = replace(plan, dataset=windows, units=Rows())
        object.__setattr__(plan, "_grid", True)
        pipe = replace(pipe, plan=plan)
    u = plan.units
    p = replace(pipe, _sources=tuple(sources))
    videos = [s for s in sources if isinstance(s, Video)]
    if isinstance(u, Clips) and videos:
        p = replace(p, _units=video_units(plan, u))
    elif isinstance(u, Clips) and not any(isinstance(s, Image) for s in sources):
        raise ValueError(
            "Pipeline: Plan(units=forebay.Clips(...)) reads clips with forebay.Video (or "
            "forebay.Image for frames stored as rows)"
        )
    check_columns(p, plan, sources)
    for i, v in enumerate(videos):
        p = _video(p, plan, v, i == 0, sources)
    images = [s for s in sources if isinstance(s, Image)]
    for i, im in enumerate(images):
        p = _image(p, plan, im, i == 0, sources)
    for s in sources:
        if isinstance(s, Audio):
            p = _audio(p, plan, s)
        elif isinstance(s, Tokens):
            p = _tokens(p, plan, s)
    if isinstance(u, Patches) and not images:
        p = _volume_patches(p, plan, sources)
    for s in sources:
        if isinstance(s, Tensor):
            p = _tensor(p, plan, s, bool(videos))
    for s in sources:
        if isinstance(s, Bytes):
            p = p._add_bytes(*s.columns)
        elif isinstance(s, Python):
            p = p._add_python(
                s.fn,
                columns=s.columns,
                collate=s.collate,
                device=s.device,
                on_error=s.on_error,
                blobs=s.blobs,
                worker_init=s.worker_init,
            )
    for s in sources:
        if isinstance(s, Fields):
            if s.rows is None:
                p = p._add_fields(*s.names, missing=s.missing)
            else:
                from forebay._offsets import Offsets

                stages: list[Offsets] = [
                    _units.row_offsets(plan.dataset, n, s.rows, "row", k, s.missing)
                    for n, k in zip(s.names, s.keys)
                ]
                p = replace(p, _maps=p._maps + tuple(stages))
        elif isinstance(s, Text):
            from forebay.text import Text as TextStage

            p = replace(
                p,
                _maps=p._maps + (TextStage(s.column, s.ops, plan.dataset, s.tokenizer, key=s.key),),
            )
            # Text alone: the rows engine reads the plan's rows.
            if not p._has_lane() and p._python is None:
                from forebay.python_stage import FieldsOf, _Python

                p = replace(p, _python=_Python(FieldsOf(), ()))
    if (
        isinstance(plan.batching, Buckets)
        and not (videos or images)
        and plan.batching.seconds is None
    ):
        raise ValueError(
            "Plan(batching=forebay.Buckets(sizes=)) batches images or clips by shape: read an "
            "forebay.Image or forebay.Video"
        )
    p = replace(p, _names=names(p, sources))
    if isinstance(u, Patches) and images:
        p = _patched(p, u, sources)
    _sets.check_pipeline(p)
    p._check_lanes()
    check_derived(p)
    return p


def derived_keys(p: Pipeline) -> dict[str, str]:
    """The batch keys `p` derives from its sources' keys, each with what it is.

    Lengths, offsets and null masks of ragged and nullable outputs, a decoder's further outputs, a
    text's tokens, each joined camera's and further image's own copies (`camera_key`, `meta_of`) and
    a mosaic's kept-box sources."""
    from forebay import _list_fields
    from forebay import _routing
    from forebay._decode import CHAT_IMAGES
    from forebay._routing import Engine
    from forebay.keys import (
        ImageKey,
        VideoKey,
        camera_key,
        count_of,
        is_null_of,
        length_of,
        mask_of,
        meta_of,
        offsets_of,
    )
    from forebay.masks import BlockMaskStage
    from forebay.mosaic import MosaicStage
    from forebay.text import Text as TextStage

    out: dict[str, str] = {}

    def add(key: str, what: str) -> None:
        out.setdefault(p._key_of(key), what)

    padded = p._padded_lists()
    for name in _list_fields(p):
        if name not in padded:
            add(offsets_of(name), f"the offsets of list field {name!r}")
        add(length_of(name), f"the lengths of list field {name!r}")
    for f in p._fields:
        add(is_null_of(f), f"the null mask of field {f!r}")
    for name, _dt, _shape, ragged, _dec in p._tensors:
        if ragged:
            add(length_of(name), f"the lengths of tensor {name!r}")
            add(offsets_of(name), f"the offsets of tensor {name!r}")
    for vd in ([p._video] if p._video is not None else []) + list(p._more_videos):
        for feat in vd.feats:
            add(length_of(feat[0]), f"the lengths of tensor {feat[0]!r}")
    # A decoder's first output is its source's key; the rest derive from it. (Each output of a
    # conversation's images is a source's.)
    for eng in p._decoders:
        outs = eng.outputs()
        for i, o in enumerate(outs):
            if i and eng.decoder.name != CHAT_IMAGES:
                add(o.name, f"the decoder output {o.name!r}")
            if o.ragged:
                add(offsets_of(o.name), f"the offsets of decoder output {o.name!r}")
                add(length_of(o.name), f"the lengths of decoder output {o.name!r}")
            if o.nullable:
                add(is_null_of(o.name), f"the null mask of decoder output {o.name!r}")
    for m in p._maps:
        if isinstance(m, TextStage) and m.tokenizer is not None:
            out.setdefault(m.out, f"the tokens of text {m.key!r}")
        if isinstance(m, BlockMaskStage):
            for c, _ in m.columns:
                out.setdefault(mask_of(c), f"the block masks of image {c!r}")
                out.setdefault(
                    count_of(mask_of(c)), f"the masked patches of image {c!r} (count_of)"
                )
        if isinstance(m, MosaicStage) and m.kept is not None:
            out.setdefault(
                m.kept, f"the sources of the kept boxes of {m.boxes!r} (forebay.keys.kept_of)"
            )
    route = p._route() if _routing.sources(p) else None
    if route is not None and route.joined:
        for b in route.branches[1:]:
            if b.engine is Engine.VIDEO:
                for vk in (VideoKey.FRAME, VideoKey.CROP, VideoKey.AUDIO, VideoKey.SHORT):
                    add(camera_key(b.name, vk.value), f"camera {b.name!r}'s {vk.value}")
            elif b.engine is Engine.IMAGE:
                for ik in (ImageKey.CROP, ImageKey.FLIP):
                    add(meta_of(b.name, ik), f"image {b.name!r}'s {ik.value}")
    for im in p._more_images:
        for ik in (ImageKey.CROP, ImageKey.FLIP):
            add(meta_of(im.key, ik), f"image {im.key!r}'s {ik.value}")
    return out


def check_derived(p: Pipeline) -> None:
    """Raise when a key the pipeline derives from a source's key is also a column of its dataset.

    Raises:
        ValueError: A derived key is a column of the dataset (the message names both)."""
    from forebay import Dataset, SourceKind
    from forebay import _manifest as M

    ds = p.plan.dataset
    if not isinstance(ds, Dataset) or ds.kind is not SourceKind.MANIFEST:
        return
    try:
        meta = M.read_meta(ds.dataset_dir.rstrip("/") + "/_forebay", ds.endpoint)
    except Exception:  # noqa: BLE001
        # An unreadable manifest: reading the dataset raises in its own words.
        return
    columns = set(meta["blob_columns"]) | set(meta["scalar_columns"])
    for key, what in derived_keys(p).items():
        if key in columns:
            raise ValueError(
                f"forebay: {what} is delivered as {key!r}, which is also a column of the dataset "
                f"{ds.dataset_dir}: name the source otherwise (name=), or rename the column"
            )


def engine_keys(p: Pipeline, s: Any) -> tuple[str, ...]:
    """The keys source `s`'s engine writes its output under, in `forebay.sources.keys(s)` order.

    A source's engine writes its column's key (an image, a tensor, a field), or a fixed one
    (`"video"` for the one camera, `"audio"`, `"tokens"`); several cameras write each camera's
    column, and a decoder its first output. `Text` and the neighbour rows of `Fields(rows=)` are
    stages that write the source's own keys."""
    from forebay._decode import CHAT_IMAGES
    from forebay.keys import VideoKey

    if isinstance(s, Image):
        if p._media is not None:
            return (VideoKey.VIDEO.value,)
        if any(d.decoder.name == CHAT_IMAGES and d.name == s.column for d in p._decoders):
            return (s.key,)
        # (the images of one column: each one's own key)
        named = any(m.key == s.key for m in p._more_images if m.name)
        named = named or (p._image is not None and p._image.name == s.key)
        return (s.key,) if named else (s.column,)
    if isinstance(s, Video):
        return (s.column,) if p._more_videos else (VideoKey.VIDEO.value,)
    if isinstance(s, Audio):
        return ("audio",)
    if isinstance(s, Tokens):
        return ("tokens",)
    if isinstance(s, Tensor):
        # (a decoder's lane writes its source's key itself)
        return (s.key,) if s.decoder is not None else (s.column,)
    if isinstance(s, Fields):
        return s.names if s.rows is None else s.keys
    if isinstance(s, Bytes):
        return s.columns
    return keys(s)


def names(p: Pipeline, sources: Sequence[Any]) -> tuple[tuple[str, str], ...]:
    """The renames of a pipeline's batches.

    `(engine key, batch key)` of each source whose name is not the key its engine writes
    (`engine_keys`). An image under a media plan is delivered in the clips' key, the Video's."""
    out: list[tuple[str, str]] = []
    for s in sources:
        if isinstance(s, Image) and p._media is not None:
            continue
        for e, k in zip(engine_keys(p, s), keys(s)):
            if e != k:
                out.append((e, k))
    return tuple(out)


def addressed(plan: Plan) -> tuple[Any, ...]:
    """The source that reads the column a plan's unit addresses, for the plan's own counts and view.

    Rows of images: the dataset's image column (`"image"`, else the first column of images), else
    the rows alone; clips: the video column (or the frames stored as image rows); spans: the audio
    column; patches: the image column, the volume's image array or the Zarr array; token windows:
    the token column."""
    from forebay.kinds import IMAGE_CODECS

    u = plan.units
    if isinstance(u, Clips):
        if u.group is not None:
            return (Image(_image_column(plan, IMAGE_CODECS) or "image"),)
        return (Video(u.column),)
    if isinstance(u, Spans):
        return (Audio(),)
    if isinstance(u, Patches):
        from forebay._windows import array_name

        array = array_name(plan.dataset)
        if array is not None:
            return (Tensor(array),)
        images = _image_column(plan, IMAGE_CODECS)
        return (Tensor("image") if images is None else Image(images),)
    if isinstance(u, TokenWindows):
        return (Tokens(),)
    audio = _image_column(plan, (Codec.FLAC, Codec.WAV, Codec.AAC))
    b = plan.batching
    if isinstance(b, Budget) or (isinstance(b, Buckets) and b.seconds is not None):
        return (Audio(audio or "audio"),)
    col = _image_column(plan, IMAGE_CODECS)
    if col is not None or (u.within is not None):
        return (Image(col or "image"),)
    if audio is not None:
        return (Audio(audio),)
    return ()


def _image_column(plan: Plan, codecs: Sequence[Codec]) -> str | None:
    """The dataset's column of one of `codecs`.

    The default name of its source when it has one, else the first."""
    kinds = _kinds(plan)
    cols = [c for c, k in kinds.items() if k.codec in codecs]
    if not kinds:
        from forebay import Pack

        return "image" if isinstance(plan.dataset, Pack) and Codec.JPEG in codecs else None
    default = "image" if Codec.JPEG in codecs else "audio"
    return default if default in cols else cols[0] if cols else None


def counting(plan: Plan) -> Pipeline:
    """The pipeline whose planner answers `Plan.samples`, `steps` and `view`."""
    from forebay import Pipeline
    from forebay.python_stage import FieldsOf, _Python

    if is_media(plan):
        return replace(Pipeline(plan), _media=media_plan(plan))
    srcs = addressed(plan)
    if not srcs:
        return replace(Pipeline(plan), _python=_Python(FieldsOf(), ()))
    p = Pipeline(plan, *srcs)
    # (a nominal output size: counting needs none, and images of many sizes then need no transform)
    if p._image is not None and p._image.size is None:
        p = replace(p, _image=replace(p._image, size=(1, 1)))
    if p._video is not None and p._video.size is None:
        p = replace(p, _video=replace(p._video, size=(2, 2)))
    return p
