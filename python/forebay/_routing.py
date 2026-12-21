"""The routing table: which engine decodes each source of a pipeline, and how the engines of one unit combine.

A source is what a pipeline reads (an image column, the tensor columns, a decoder's column, ...). Each one reads the
plan's unit (a row, a clip, a box, a grid window, a token window), and the table maps `(content, unit)` to the engine
that decodes it there. Sources that map to one engine share it when that engine reads several columns at once (the
tensor engine), or when they are read with another source's medium (a clip's audio and tensors, with the first
camera's video), and otherwise each has an engine of its own (each camera, each decoded column). Several engines
over one plan run as one native join, which needs every engine to have a join adapter and to read the same unit.
Nothing here reads data: a route is a function of the pipeline's sources and the plan.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from forebay.options import Codec

if TYPE_CHECKING:
    from forebay import Pipeline


class Content(Enum):
    """What a source is."""

    IMAGE = "image"
    TENSOR = "tensor"
    DECODED = "decoded"
    BYTES = "bytes"
    AUDIO = "audio"
    VIDEO = "video"
    TOKENS = "tokens"
    VOLUME = "volume"
    ARRAY = "array"
    PYTHON = "python"
    FIELDS = "fields"


class Unit(Enum):
    """What one sample of the plan is."""

    ROWS = "Rows"
    CLIPS = "Clips"
    SPANS = "Spans"
    BOXES = "Boxes"
    GRID = "Grid"
    TOKEN_WINDOWS = "TokenWindows"
    MEDIA = "Media"
    """A media plan's sample (`forebay._media`): an image row, or a clip of a video row."""


class Engine(Enum):
    """What decodes a source."""

    IMAGE = "image"
    TENSOR = "tensor"
    DECODE = "decode"
    AUDIO = "audio"
    VIDEO = "video"
    TOKENS = "tokens"
    BOXES = "boxes"
    ROWS = "rows"


#: The engine that decodes each content on each unit. A pair missing here cannot be read.
ROUTES: dict[tuple[Content, Unit], Engine] = {
    (Content.IMAGE, Unit.ROWS): Engine.IMAGE,
    (Content.IMAGE, Unit.CLIPS): Engine.IMAGE,
    (Content.TENSOR, Unit.ROWS): Engine.TENSOR,
    (
        Content.TENSOR,
        Unit.CLIPS,
    ): Engine.VIDEO,  # (a clip's tensors: the video engine cuts them to the clip)
    (Content.TENSOR, Unit.BOXES): Engine.TENSOR,  # (each box's row's tensors)
    (Content.TENSOR, Unit.GRID): Engine.TENSOR,  # (each window's row's tensors)
    (Content.DECODED, Unit.ROWS): Engine.DECODE,
    (Content.DECODED, Unit.BOXES): Engine.DECODE,
    (Content.TENSOR, Unit.SPANS): Engine.TENSOR,  # (each span's row's tensors)
    (Content.DECODED, Unit.SPANS): Engine.DECODE,
    (Content.BYTES, Unit.SPANS): Engine.DECODE,
    (Content.BYTES, Unit.ROWS): Engine.DECODE,
    (Content.BYTES, Unit.BOXES): Engine.DECODE,
    (Content.BYTES, Unit.GRID): Engine.DECODE,
    (Content.AUDIO, Unit.ROWS): Engine.AUDIO,
    (Content.AUDIO, Unit.SPANS): Engine.AUDIO,
    (
        Content.AUDIO,
        Unit.CLIPS,
    ): Engine.VIDEO,  # (a clip's sound: the video engine reads it with the clip)
    (Content.VIDEO, Unit.CLIPS): Engine.VIDEO,
    (Content.IMAGE, Unit.MEDIA): Engine.IMAGE,  # (a media plan's image steps)
    (Content.VIDEO, Unit.MEDIA): Engine.VIDEO,  # (a media plan's clip steps)
    (
        Content.TENSOR,
        Unit.MEDIA,
    ): Engine.TENSOR,  # (a media plan's steps of cached tensors, either medium)
    (Content.TOKENS, Unit.TOKEN_WINDOWS): Engine.TOKENS,
    (Content.VOLUME, Unit.BOXES): Engine.BOXES,
    (Content.ARRAY, Unit.GRID): Engine.BOXES,
    (Content.PYTHON, Unit.ROWS): Engine.ROWS,
    (Content.FIELDS, Unit.ROWS): Engine.ROWS,
}

#: The columns of a volume dataset that the box engine reads (`forebay.tools.ingest_volumes`): its arrays.
VOLUME_COLUMNS = ("image", "label")

#: Engines that read several of a pipeline's sources in one engine (their sources share a branch): the box engine
#: cuts every chunked array of its unit.
SHARED: frozenset[Engine] = frozenset({Engine.TENSOR, Engine.ROWS, Engine.BOXES})

#: What a tensor column whose kind has one of these codecs is: a chunked array, cut box by box (or window by window)
#: by the box engine rather than read whole per row by the tensor engine.
CHUNKED: dict[Codec, Content] = {Codec.VOLUME: Content.VOLUME, Codec.ZARR: Content.ARRAY}

#: Sources an engine reads with its own medium, in the branch of the first source of that medium: a clip's audio
#: and tensor columns are read by the video engine of the first camera.
COMPANIONS: dict[Engine, Content] = {Engine.VIDEO: Content.VIDEO}

#: Engines with a join adapter, by the unit they join on: their branches join natively over one plan's groups.
JOINS: dict[Unit, frozenset[Engine]] = {
    Unit.ROWS: frozenset({Engine.IMAGE, Engine.TENSOR, Engine.DECODE, Engine.AUDIO}),
    Unit.SPANS: frozenset({Engine.AUDIO, Engine.TENSOR, Engine.DECODE}),
    Unit.CLIPS: frozenset({Engine.VIDEO}),
    Unit.BOXES: frozenset({Engine.BOXES, Engine.TENSOR, Engine.DECODE}),
    Unit.GRID: frozenset({Engine.BOXES, Engine.TENSOR, Engine.DECODE}),
}

#: Engines that take a plan's steps by unit, each step one engine's, so their branches take turns rather than join:
#: per unit, the sets of engines that may. A media plan's image steps are the image engine's and its clip steps the
#: video engine's; or the tensor engine takes every step (cached tensors of images and clips, each step's shapes
#: its key's).
STEPPED: dict[Unit, tuple[frozenset[Engine], ...]] = {
    Unit.MEDIA: (frozenset({Engine.IMAGE, Engine.VIDEO}), frozenset({Engine.TENSOR})),
}

#: Joined engines that plan their own storage-window reads: they take no window plan shared by a join.
OWN_WINDOWS: frozenset[Engine] = frozenset({Engine.AUDIO, Engine.VIDEO})


@dataclass(frozen=True)
class Source:
    """One source of a pipeline: what it is, the columns it reads, and the unit it reads."""

    content: Content
    columns: tuple[str, ...]
    unit: Unit


@dataclass(frozen=True)
class Branch:
    """One engine of a route, with the sources it decodes."""

    engine: Engine
    sources: tuple[Source, ...]

    @property
    def name(self) -> str:
        """The branch's name in a join: its one column, or its engine's name for an engine of several columns."""
        if self.engine is Engine.TENSOR:
            return "tensors"
        if self.engine in COMPANIONS:
            return self.sources[0].columns[0]
        cols = [c for s in self.sources for c in s.columns]
        return cols[0] if len(cols) == 1 and self.engine not in SHARED else self.engine.value


@dataclass(frozen=True)
class Route:
    """A pipeline's engines over the plan's unit: one branch, or several joined natively."""

    unit: Unit
    branches: tuple[Branch, ...]

    @property
    def engine(self) -> Engine:
        """The engine of a route of one branch."""
        assert len(self.branches) == 1, "a route of several branches is a join"
        return self.branches[0].engine

    @property
    def joined(self) -> bool:
        """Whether the route runs several engines as one native join."""
        return len(self.branches) > 1 and not self.stepped

    @property
    def stepped(self) -> bool:
        """Whether the route's engines take the plan's steps, each step one engine's (a media plan's)."""
        return self.unit in STEPPED


def sources(pipe: Pipeline) -> list[Source]:
    """The sources a pipeline reads, each with the unit it reads, in the order its branches run.

    The plan's unit is the pipeline's clip (a video, or image clips), box, grid window or token window when it has
    one, an audio span (`seconds=`), and otherwise a row. A box or window source runs first: the other sources of
    its unit read each box's row. Tensor, decoded and raw byte columns read the plan's unit, and the table says
    whether they can. Each decoded and each raw byte column is a source of its own: one decode engine each."""
    from forebay.python_stage import FieldsOf
    from forebay.windows import Windowed

    images = ([pipe._image] if pipe._image is not None else []) + list(pipe._more_images)
    fn = pipe._python.fn if pipe._python is not None else None
    if pipe._media is not None:
        unit = Unit.MEDIA
    elif pipe._video is not None or any(im.clips is not None for im in images):
        unit = Unit.CLIPS
    elif pipe._patches is not None:
        unit = Unit.BOXES
    elif isinstance(fn, Windowed):
        unit = Unit.GRID
    elif pipe._tokens is not None:
        unit = Unit.TOKEN_WINDOWS
    elif pipe._audio is not None and pipe._audio.window is not None:
        unit = Unit.SPANS
    else:
        unit = Unit.ROWS
    out: list[Source] = []
    if pipe._patches is not None:
        out.append(Source(Content.VOLUME, VOLUME_COLUMNS, Unit.BOXES))
    if isinstance(fn, Windowed):
        out.append(Source(Content.ARRAY, (), Unit.GRID))  # (its array is not a dataset column)
    for vd in ([pipe._video] if pipe._video is not None else []) + list(pipe._more_videos):
        out.append(Source(Content.VIDEO, (vd.column,), unit if unit is Unit.MEDIA else Unit.CLIPS))
    out.extend(
        Source(
            Content.IMAGE,
            (im.column,),
            unit if unit is Unit.MEDIA else Unit.CLIPS if im.clips is not None else Unit.ROWS,
        )
        for im in images
    )
    if pipe._tensors:
        chunked = _chunked(pipe, unit, fn)
        out.extend(Source(content, (c,), unit) for c, content in chunked.items())
        rows = tuple(t[0] for t in pipe._tensors if t[0] not in chunked)
        if rows:
            out.append(Source(Content.TENSOR, rows, unit))
    if pipe._audio is not None:
        au = pipe._audio
        out.append(
            Source(
                Content.AUDIO,
                (au.blob,),
                unit if unit is Unit.CLIPS else Unit.SPANS if au.window is not None else Unit.ROWS,
            )
        )
    if pipe._tokens is not None:
        out.append(Source(Content.TOKENS, (pipe._tokens.column,), Unit.TOKEN_WINDOWS))
    out.extend(Source(Content.DECODED, (d.decoder.column,), unit) for d in pipe._decoders)
    if isinstance(fn, Windowed):
        pass  # (the grid's source, first)
    elif isinstance(fn, FieldsOf):
        out.append(Source(Content.FIELDS, (), Unit.ROWS))
    elif fn is not None:
        assert pipe._python is not None
        out.append(Source(Content.PYTHON, pipe._python.columns or (), Unit.ROWS))
    out.extend(Source(Content.BYTES, (c,), unit) for c in pipe._bytes)
    return out


def _chunked(pipe: Pipeline, unit: Unit, fn: object) -> dict[str, Content]:
    """The pipeline's tensor columns that are chunked arrays, by their content, on boxes or a grid (else none).

    The dataset's kinds say which: `Codec.VOLUME` (a volume dataset's image and label) and `Codec.ZARR` (the array
    `forebay.index.zarr` indexed). On a grid, the chunked column must be the grid's own array.

    Raises:
        ValueError: A chunked column on a grid is not the array the grid cuts."""
    from forebay.kinds import _kinds_of
    from forebay.windows import Windowed

    if unit not in (Unit.BOXES, Unit.GRID):
        return {}
    ks = _kinds_of(pipe.plan.dataset)
    out = {
        t[0]: CHUNKED[k.codec]
        for t in pipe._tensors
        if (k := ks.get(t[0])) is not None and k.codec in CHUNKED
    }
    if unit is Unit.GRID and isinstance(fn, Windowed):
        other = [c for c in out if c != fn.name]
        if other:
            raise ValueError(
                f"forebay: tensor {other[0]!r} is a chunked array, but the grid cuts {fn.name!r}: a grid "
                "reads windows of its own array"
            )
    return out


def route(pipe: Pipeline) -> Route:
    """The pipeline's route: its sources' engines from the table, grouped into branches.

    Raises:
        ValueError: The pipeline reads nothing, a source cannot be read on the plan's unit, or its engines cannot be
            combined (another unit, or an engine without a join adapter)."""
    srcs = sources(pipe)
    if not srcs:
        raise ValueError("forebay.Pipeline(plan, *sources): the pipeline reads no source")
    units = {s.unit for s in srcs}
    if len(units) > 1:
        by = "; ".join(f"{_what(s)} reads {s.unit.value}" for s in srcs)
        raise ValueError(
            f"forebay: this pipeline's sources read different units ({by}): sources combine when they "
            "read the same unit (a video's clips with their audio and tensor columns, or rows of "
            "images, tensors, decoded and raw byte columns)"
        )
    unit = units.pop()
    branches: list[Branch] = []
    for s in srcs:
        engine = ROUTES.get((s.content, s.unit))
        if engine is None:
            raise ValueError(f"forebay: {_what(s)} cannot be read on {s.unit.value}")
        own = COMPANIONS.get(engine)
        shared = (
            next((i for i, b in enumerate(branches) if b.engine is engine), None)
            if engine in SHARED or (own is not None and s.content is not own)
            else None
        )
        if shared is None:
            branches.append(Branch(engine, (s,)))
        else:
            branches[shared] = Branch(engine, branches[shared].sources + (s,))
    if Engine.VIDEO in {b.engine for b in branches} and not any(
        s.content is Content.VIDEO for s in srcs
    ):
        raise ValueError(
            "forebay: a clip's audio and tensor columns are read with its video: add forebay.Video(...) "
            "first, or read the image clips alone"
        )
    if unit in STEPPED:
        engines = {b.engine for b in branches}
        one = all(len(b.sources) == 1 for b in branches if b.engine not in SHARED)
        if not one or not any(engines <= ok for ok in STEPPED[unit]):
            raise ValueError(
                f"forebay: a media plan's steps are read by one image and one video source, or by "
                f"tensor columns alone; {' + '.join(_what(s) for b in branches for s in b.sources)} "
                "cannot take them"
            )
        return Route(unit, tuple(branches))
    if len(branches) > 1:
        joinable = JOINS.get(unit, frozenset())
        missing = [b for b in branches if b.engine not in joinable]
        if missing:
            names = " + ".join(_what(s) for b in branches for s in b.sources)
            raise ValueError(
                f"forebay: this pipeline reads {names}, and the {missing[0].engine.value} engine has no "
                f"join adapter on {unit.value}: rows of images, audio, tensors, decoded and raw byte "
                "columns join, as do audio spans with their rows' tensors, decoded and raw byte columns, "
                "the clips of several cameras with their audio and tensor columns, and boxes or windows "
                "with their rows' tensors, decoded and raw byte columns"
            )
    return Route(unit, tuple(branches))


def _what(s: Source) -> str:
    """A source as error messages name it."""
    cols = ", ".join(repr(c) for c in s.columns)
    return f"{s.content.value} {cols}" if cols else s.content.value
