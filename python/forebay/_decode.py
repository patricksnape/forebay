"""Decoders on the CPU: `forebay.Decoder` and the decode engine that runs one.

A decoder is Rust code linked into forebay's build and registered by name (see the guide "Custom
formats"). The engine plans the steps, reads each row's bytes of the decoder's column, runs the
decoder on its threads, replaces a failed example with another of its batch, and delivers the
outputs the decoder declares. A pipeline runs one engine per decoded column; several join natively,
as the pipeline's other engines do. The interface is unstable until forebay 0.1.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

import numpy as np

from forebay import _trace
from forebay.keys import _ZEROED, Meta, field_of, is_null_of, length_of, offsets_of
from forebay.options import DType, Interpolation

if TYPE_CHECKING:
    from forebay import Pipeline, _Lane
    from forebay._outputs import Output
    from forebay.kinds import Kind

OptionValue: TypeAlias = bool | int | float | str | Sequence[int]


#: The decoder of the images of conversations (`Codec.IMAGES`), which `forebay.Image` reads. Its
#: options: "patches", the batch key of the patches, and `whole_option(key)`, `[height, width,
#: filter]`, for each batch key of whole images.
CHAT_IMAGES = "chat_images"
#: What each row of its column starts with.
CHAT_MAGIC = b"FBTL"
#: The numbers its options and containers give the filters it resizes with (`resample::Filter`).
FILTERS = {Interpolation.BILINEAR: 0, Interpolation.BICUBIC: 1, Interpolation.LANCZOS: 4}
#: The whole images no `transform` has sized.
UNSIZED = [0, 0, 0]


def whole_option(key: str) -> str:
    """The `CHAT_IMAGES` option that delivers whole images as batch key `key`."""
    return f"image.{key}"


class DecoderOutput(NamedTuple):
    """One output a decoder declares.

    Attributes:
        name: Its batch key.
        dtype: Its element type.
        ragged: Whether each sample has its own number of rows. A ragged output arrives as its rows
            concatenated over the batch, `(rows, *shape)`, beside
            `batch[forebay.keys.offsets_of(name)]` (`B + 1` int64 offsets from 0) and
            `batch[forebay.keys.length_of(name)]` (`B` int64 row counts).
        shape: The shape of one sample (fixed) or of one row (ragged).
        nullable: Whether a sample can be null: the batch then carries
            `batch[forebay.keys.is_null_of(name)]`, a bool mask, True at each null (whose values are
            zero, or no rows).
    """

    name: str
    dtype: DType
    ragged: bool
    shape: tuple[int, ...]
    nullable: bool


@dataclass(frozen=True)
class Decoder:
    """A decoder of this build, for a column whose format has no `Kind` codec.

    Use it as `forebay.Tensor(column, decoder=)`.

    Unstable until forebay 0.1. A decoder turns each row's bytes of one blob column into the outputs
    it declares, on the engine's threads. The decoders are Rust code linked into forebay's build,
    listed by `forebay.Decoder.available()`; the guide [Custom formats](../guides/custom-formats.md)
    shows how to add one. A decoder also reads its column's [`Kind`][forebay.kinds.Kind] from the
    dataset's manifest.

    ```python
    pipe = forebay.Pipeline(plan, forebay.Tensor("cloud", decoder=forebay.Decoder("pointcloud")))
    ```

    Args:
        name: The decoder's registered name, such as `"pointcloud"`.
        options: The decoder's options: settings that change what it delivers (bools, ints, floats,
            strings or lists of ints).
        column: The blob column it decodes; the source that holds the decoder sets it.
    """

    name: str
    options: Mapping[str, OptionValue] = field(default_factory=dict)
    #: The column it decodes: the source's (`forebay.Tensor(column, decoder=)`).
    column: str = ""

    @staticmethod
    def available() -> dict[str, str]:
        """Return the decoders of this build: each registered name with a one-line description."""
        from forebay import _forebay

        return dict(_forebay.decoders())

    def outputs(self, kind: Kind | None = None) -> list[DecoderOutput]:
        """Return the outputs this decoder declares for its column, options and column kind.

        Args:
            kind: The column's kind, as `forebay.kinds.kinds(dataset)[column]` gives it. `None`: the
                column has none (a decoder that needs one refuses).

        Raises:
            ValueError: No decoder of this build has the name (the error lists those that exist), or
                the decoder refuses the options or the kind."""
        from forebay import _forebay

        k = (
            None
            if kind is None
            else (
                kind.codec.value,
                None if kind.dtype is None else kind.dtype.value,
                None if kind.shape is None else list(kind.shape),
            )
        )
        return [
            DecoderOutput(n, DType(dt), ragged, tuple(dims), nullable)
            for n, dt, ragged, dims, nullable in _forebay.decoder_outputs(
                self.name, self.column, dict(self.options), k
            )
        ]


@dataclass(frozen=True)
class Decoded:
    """One decode engine of a pipeline: its decoder.

    The engine reads `Tensor(decoder=)`, a column of rows of different lengths."""

    decoder: Decoder
    #: The decoder's column's kind in the pipeline's dataset (None without one).
    kind: Kind | None = None
    #: The source's batch key, which the first output takes and the others start with
    #: (`forebay.keys.field_of`). `None`: each output keeps the decoder's name for it.
    key: str | None = None

    @property
    def name(self) -> str:
        """Its name among a pipeline's sources: its key, else its column."""
        return self.key or self.decoder.column

    def outputs(self) -> list[DecoderOutput]:
        """The decoder's outputs, each under its batch key.

        Each lane writes its own keys, so two columns read by one decoder do not collide."""
        outs = self.decoder.outputs(self.kind)
        if self.key is None:
            return outs
        return [
            o._replace(name=self.key if i == 0 else field_of(self.key, o.name))
            for i, o in enumerate(outs)
        ]

    def keys(self) -> dict[str, str]:
        """Every batch key the decoder's outputs write, with what writes it."""
        return keys(self.outputs())

    def declarations(self) -> dict[str, Output]:
        """The declarations (`forebay._outputs`) of the decoder's batch keys."""
        return declarations(self.outputs())


def keys(outputs: Sequence[DecoderOutput]) -> dict[str, str]:
    """Every batch key a decoder's outputs write, each with what writes it."""
    owned: dict[str, str] = {}
    for o in outputs:
        owned[o.name] = f"the decoder output {o.name!r}"
        if o.ragged:
            owned[offsets_of(o.name)] = (
                f"the offsets of decoder output {o.name!r} (forebay.keys.offsets_of)"
            )
            owned[length_of(o.name)] = (
                f"the lengths of decoder output {o.name!r} (forebay.keys.length_of)"
            )
        if o.nullable:
            owned[is_null_of(o.name)] = (
                f"the null mask of decoder output {o.name!r} (forebay.keys.is_null_of)"
            )
    return owned


def declarations(outputs: Sequence[DecoderOutput]) -> dict[str, Output]:
    """The declarations (`forebay._outputs`) of a decoder's batch keys."""
    from forebay._outputs import Output, Place, Slicing

    out: dict[str, Output] = {}
    dev = Place.OUTPUT
    for o in outputs:
        mask = is_null_of(o.name) if o.nullable else None
        if o.ragged:
            out[o.name] = Output(
                Slicing.RAGGED, o.dtype, dev, null_mask=mask, offsets=offsets_of(o.name)
            )
            out[offsets_of(o.name)] = Output(Slicing.OFFSETS, DType.INT64, dev, of=o.name)
            out[length_of(o.name)] = Output(Slicing.SAMPLE, DType.INT64, dev)
        else:
            out[o.name] = Output(Slicing.SAMPLE, o.dtype, dev, null_mask=mask)
        if mask is not None:
            out[mask] = Output(Slicing.SAMPLE, DType.BOOL, dev, mask_of=o.name)
    return out


#: The engine of `Bytes`: a decode lane of a column's stored bytes, one ragged uint8 output.
RAW_BYTES = "raw_bytes"


def decode_lane(
    pipe: Pipeline, engines: list[_Lane], feed: Any = None
) -> tuple[Any, Callable[[Any], tuple[int, Any]]]:
    """Open a pipeline's decode engine, and the function turning its `next()` into a step's batch.

    The engine decodes the pipeline's one decoder's column (`Tensor(decoder=)`), or its one raw byte
    column, whose batch holds the samples' bytes as a list.

    Args:
        pipe: A pipeline with one decoder and no other engine, or with one raw byte column and no
            other engine.
        engines: Receives the engine, so the caller can close it.
        feed: A native join's `JoinFeed`: the engine takes its groups from it and reports its
            failures to the join.

    Returns:
        The engine, and the function of its `next()` that returns `(step, batch)`.
    """
    from forebay import Spans, _forebay, _resolve_fields, attributes
    from forebay.python_stage import knobs, pinned_bytes

    assert len(pipe._decoders) + len(pipe._bytes) == 1, (
        "a decode engine per decoded or raw byte column"
    )
    renamed: dict[str, str] = {}
    if pipe._decoders:
        d = pipe._decoders[0]
        dec = d.decoder
        name, column, options, raw = dec.name, dec.column, dict(dec.options), False
        renamed = {
            o.name: k.name for o, k in zip(dec.outputs(d.kind), d.outputs()) if o.name != k.name
        }
    else:
        name, column, options, raw = RAW_BYTES, pipe._bytes[0], {}, True
    p = pipe.plan
    threads, lookahead, steps_in_flight = knobs(pipe)
    kw: dict[str, Any] = dict(
        seed=p.seed,
        dp_size=p.world_size,
        dp_rank=p.rank,
        shuffle=p.shuffle.value,
        io_limit=max(pipe._io_limit, 32),
        endpoint=p.dataset.endpoint,
        region=p.dataset.region,
        start_step=pipe._start_step or 0,
        threads=threads,
        lookahead=lookahead,
        steps_in_flight=steps_in_flight,
        on_failure=pipe._engine_policy(),
        failure_log=pipe._log_as(pipe._decoders[0].name if not raw else column),
        # (raw bytes stay on the host: a batch holds them as Python bytes)
        device=None if raw else pipe._device,
        pinned_bytes=pinned_bytes(pipe),
        report_failures=feed is not None,
        feed=feed,
    )
    kw.update(pipe._spec_kw())
    if not raw and isinstance(p.units, Spans) and p.units.seconds is not None:
        # (each item is told the span its sample covers, as the audio engine cuts it)
        durations = np.asarray(attributes(p.dataset)["duration"], np.float64)
        kw["spans"] = (float(p.units.seconds), durations.tolist())
    lane = _forebay.DecodeLane(name, column, p.dataset._root, p.local_batch_size, options, **kw)
    engines.append(lane)
    fields = _resolve_fields(pipe) if pipe._fields else None
    lib = pipe._lib

    def array(col: _forebay.Column | _forebay.GpuTensor, shape: Sequence[int]) -> Any:
        if isinstance(col, _forebay.Column):
            return lib.device(np.frombuffer(col, np.dtype(col.dtype)).reshape(shape))
        return lib.wrap(col)

    def batch_of(got: Any) -> tuple[int, Any]:
        step, rows, positions, epochs, draws, failures, outs, valid, zeroed = got
        b: dict[str, Any] = {}
        for key, col, shape, offsets, nulls in outs:
            key = renamed.get(key, key)
            if raw:
                values = memoryview(col).cast("B")
                ends = np.frombuffer(offsets[0], np.int64).tolist()
                b[key] = [values[ends[i] : ends[i + 1]].tobytes() for i in range(len(rows))]
                continue
            b[key] = array(col, shape)
            if offsets is not None:
                b[offsets_of(key)] = array(offsets[0], [len(rows) + 1])
                b[length_of(key)] = array(offsets[1], [len(rows)])
            if nulls is not None:
                b[is_null_of(key)] = array(nulls, [len(rows)])
        r = np.asarray(rows, np.int64)
        if fields:
            b.update({k: lib.device(v[r]) for k, v in fields.items()})
        b.update(
            {
                Meta.ROW.value: r,
                Meta.POSITION.value: np.asarray(positions, np.int64),
                Meta.EPOCH.value: np.asarray(epochs, np.int64),
                Meta.DRAW.value: np.asarray(draws, np.int64),
                Meta.FAILURES.value: int(failures),
                "_valid": int(valid),
            }
        )
        if zeroed:
            b[_ZEROED] = zeroed
        return step, b

    return lane, batch_of


def iter_decoded(pipe: Pipeline, engines: list[_Lane]) -> Generator[tuple[int, Any], None, None]:
    """Run a pipeline of one decoder, or one raw byte column.

    The engine plans, reads and decodes each step.

    Args:
        pipe: A pipeline with one decoder, or one raw byte column.
        engines: Receives the decode engine, so the caller can close it.

    Yields:
        `(step, batch)` in plan order.
    """
    lane, batch_of = decode_lane(pipe, engines)
    while True:
        step, b = _trace.next_batch(lane, batch_of)
        pipe._propose(step + 1)
        yield step, b
