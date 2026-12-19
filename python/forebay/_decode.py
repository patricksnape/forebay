"""Decoders on the CPU: `forebay.Decoder` and the decode lane that runs one.

A decoder is Rust code linked into forebay's build and registered by name (see the guide "Writing a lane for a new
data type"). The engine plans the steps, reads each row's bytes of the decoder's column, runs the decoder on its
threads, replaces a failed example with another of its batch, and delivers the outputs the decoder declares. The
interface is unstable until forebay 0.1.
"""
from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

import numpy as np

from forebay.keys import Meta, is_null_of, length_of, offsets_of
from forebay.options import DType

if TYPE_CHECKING:
    from forebay import Pipeline, _Lane
    from forebay._outputs import Output
    from forebay.kinds import Kind

#: A decoder option's value.
OptionValue: TypeAlias = bool | int | float | str | Sequence[int]


class DecoderOutput(NamedTuple):
    """One output a decoder declares.

    Attributes:
        name: Its batch key.
        dtype: Its element type.
        ragged: Whether each sample has its own number of rows. A ragged output arrives as its rows concatenated
            over the batch, `(rows, *shape)`, beside `batch[forebay.keys.offsets_of(name)]` (`B + 1` int64 offsets
            from 0) and `batch[forebay.keys.length_of(name)]` (`B` int64 row counts).
        shape: The shape of one sample (fixed) or of one row (ragged).
        nullable: Whether a sample can be null: the batch then carries `batch[forebay.keys.is_null_of(name)]`, a
            bool mask, True at each null (whose values are zero, or no rows).
    """

    name: str
    dtype: DType
    ragged: bool
    shape: tuple[int, ...]
    nullable: bool


@dataclass(frozen=True)
class Decoder:
    """A decoder of this build, for [`Pipeline.lane`][forebay.Pipeline.lane]. Unstable until forebay 0.1.

    A decoder turns each row's bytes of one blob column into the outputs it declares, on the engine's threads. The
    decoders are Rust code linked into forebay's build, listed by `forebay.Decoder.available()`; the guide
    "Writing a lane for a new data type" shows how to add one.

    A decoder also reads its column's [`Kind`][forebay.kinds.Kind] from the dataset's manifest: `npy` takes no
    options, and delivers the rows of a column of raw rows (`Kind(forebay.Codec.RAW, dtype, (None, *row))`: `.npy`
    files indexed by `forebay.index.files` or `forebay.index.table`, or a `forebay.writer.Tensor(dtype, (None, ...))`
    column).

    ```python
    pipe = forebay.Pipeline(plan).lane(forebay.Decoder("npy", column="emb"))
    ```

    Args:
        name: The decoder's registered name, such as `"pointcloud"` or `"npy"`.
        column: The blob column it decodes.
        options: The decoder's options: settings that change what it delivers (bools, ints, floats, strings or
            lists of ints).
    """

    name: str
    column: str
    options: Mapping[str, OptionValue] = field(default_factory=dict)

    @staticmethod
    def available() -> dict[str, str]:
        """Return the decoders of this build: each registered name with a one-line description."""
        from forebay import _forebay

        return dict(_forebay.decoders())

    def outputs(self, kind: Kind | None = None) -> list[DecoderOutput]:
        """Return the outputs this decoder declares for its column, its options and the column's kind.

        Args:
            kind: The column's kind, as `forebay.kinds.kinds(dataset)[column]` gives it. `None`: the column has
                none (a decoder that needs one refuses).

        Raises:
            ValueError: No decoder of this build has the name (the error lists those that exist), or the decoder
                refuses the options or the kind."""
        from forebay import _forebay

        k = None if kind is None else (kind.codec.value, None if kind.dtype is None else kind.dtype.value,
                                       None if kind.shape is None else list(kind.shape))
        return [DecoderOutput(n, DType(dt), ragged, tuple(dims), nullable)
                for n, dt, ragged, dims, nullable in _forebay.decoder_outputs(self.name, self.column,
                                                                              dict(self.options), k)]


@dataclass(frozen=True)
class Decoded:
    """The function of a pipeline whose lane is a decoder (`Pipeline.lane`): the engine decodes, so it is never called."""

    decoder: Decoder
    #: The decoder's column's kind in the pipeline's dataset (None without one).
    kind: Kind | None = None

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Raise: a decode lane runs in the engine.

        Args:
            sample: The sample."""
        raise RuntimeError("forebay: a decode lane runs in the engine; it calls no Python per sample")

    def label(self) -> str:
        """How the pipeline's repr names the lane."""
        return f"lane({self.decoder.name!r}, {self.decoder.column!r})"

    def keys(self) -> dict[str, str]:
        """Every batch key the decoder's outputs write, with what writes it."""
        return keys(self.decoder.outputs(self.kind))

    def declarations(self) -> dict[str, Output]:
        """The declarations (`forebay._outputs`) of the decoder's batch keys."""
        return declarations(self.decoder.outputs(self.kind))


def keys(outputs: Sequence[DecoderOutput]) -> dict[str, str]:
    """Every batch key a decoder's outputs write, each with what writes it."""
    owned: dict[str, str] = {}
    for o in outputs:
        owned[o.name] = f"the decoder output {o.name!r}"
        if o.ragged:
            owned[offsets_of(o.name)] = f"the offsets of decoder output {o.name!r} (forebay.keys.offsets_of)"
            owned[length_of(o.name)] = f"the lengths of decoder output {o.name!r} (forebay.keys.length_of)"
        if o.nullable:
            owned[is_null_of(o.name)] = f"the null mask of decoder output {o.name!r} (forebay.keys.is_null_of)"
    return owned


def declarations(outputs: Sequence[DecoderOutput]) -> dict[str, Output]:
    """The declarations (`forebay._outputs`) of a decoder's batch keys."""
    from forebay._outputs import Output, Place, Slicing

    out: dict[str, Output] = {}
    dev = Place.OUTPUT
    for o in outputs:
        mask = is_null_of(o.name) if o.nullable else None
        if o.ragged:
            out[o.name] = Output(Slicing.RAGGED, o.dtype, dev, null_mask=mask, offsets=offsets_of(o.name))
            out[offsets_of(o.name)] = Output(Slicing.OFFSETS, DType.INT64, dev, of=o.name)
            out[length_of(o.name)] = Output(Slicing.SAMPLE, DType.INT64, dev)
        else:
            out[o.name] = Output(Slicing.SAMPLE, o.dtype, dev, null_mask=mask)
        if mask is not None:
            out[mask] = Output(Slicing.SAMPLE, DType.BOOL, dev, mask_of=o.name)
    return out


#: The engine of `Pipeline.raw_bytes`: a decode lane of a column's stored bytes, one ragged uint8 output.
RAW_BYTES = "raw_bytes"


def decode_lane(pipe: Pipeline, lanes: list[_Lane], feed: Any = None) -> tuple[Any, Callable[[Any], tuple[int, Any]]]:
    """Open a pipeline's decode lane, and the function that turns its `next()` into a step's batch.

    The lane decodes the pipeline's decoder's column (`Pipeline.lane`), or its one raw byte column, whose batch holds
    the samples' bytes as a list.

    Args:
        pipe: A pipeline with a decode lane, or with one raw byte column and no other lane.
        lanes: Receives the lane, so the caller can close it.
        feed: A native join's `JoinFeed`: the lane takes its groups from it and reports its failures to the join.

    Returns:
        The lane, and the function of its `next()` that returns `(step, batch)`.
    """
    from forebay import _forebay, _resolve_fields
    from forebay.python_stage import knobs, pinned_bytes

    spec = pipe._python
    if spec is not None:
        assert isinstance(spec.fn, Decoded)
        name, column, options, raw = spec.fn.decoder.name, spec.fn.decoder.column, dict(spec.fn.decoder.options), False
    else:
        assert len(pipe._bytes) == 1, "a decode lane per raw byte column"
        name, column, options, raw = RAW_BYTES, pipe._bytes[0], {}, True
    p = pipe.plan
    threads, lookahead, steps_in_flight = knobs(pipe)
    kw: dict[str, Any] = dict(seed=p.seed, dp_size=p.world_size, dp_rank=p.rank, shuffle=p.shuffle.value,
                              io_limit=max(pipe._io_limit, 32), endpoint=p.source.endpoint, region=p.source.region,
                              start_step=pipe._start_step or 0, threads=threads, lookahead=lookahead,
                              steps_in_flight=steps_in_flight, failed_step=pipe._failed_step.value,
                              # (raw bytes stay on the host: a batch holds them as Python bytes)
                              device=None if raw else pipe._device, pinned_bytes=pinned_bytes(pipe),
                              report_failures=feed is not None, feed=feed)
    kw.update(pipe._spec_kw())
    lane = _forebay.DecodeLane(name, column, p.source.uri, p.local_batch_size, options, **kw)
    lanes.append(lane)
    fields = _resolve_fields(pipe) if pipe._fields else None
    lib = pipe._lib

    def array(col: _forebay.Column | _forebay.GpuTensor, shape: Sequence[int]) -> Any:
        if isinstance(col, _forebay.Column):
            return lib.device(np.frombuffer(col, np.dtype(col.dtype)).reshape(shape))
        return lib.wrap(col)  # (a GPU lane's output, uploaded on its stream)

    def batch_of(got: Any) -> tuple[int, Any]:
        step, rows, positions, epochs, draws, failures, outs, valid = got
        b: dict[str, Any] = {}
        for key, col, shape, offsets, nulls in outs:
            if raw:  # (each sample's bytes, from the values and their offsets)
                values = memoryview(col).cast("B")
                ends = np.frombuffer(offsets[0], np.int64).tolist()
                b[key] = [values[ends[i]:ends[i + 1]].tobytes() for i in range(len(rows))]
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
        b.update({Meta.ROW.value: r, Meta.POSITION.value: np.asarray(positions, np.int64),
                  Meta.EPOCH.value: np.asarray(epochs, np.int64), Meta.DRAW.value: np.asarray(draws, np.int64),
                  Meta.FAILURES.value: int(failures), "_valid": int(valid)})
        return step, b

    return lane, batch_of


def iter_decoded(pipe: Pipeline, lanes: list[_Lane]) -> Generator[tuple[int, Any], None, None]:
    """Run a pipeline whose lane is a decoder, or one raw byte column: the engine plans, reads and decodes each step.

    Args:
        pipe: A pipeline with a decode lane, or one raw byte column.
        lanes: Receives the decode lane, so the caller can close it.

    Yields:
        `(step, batch)` in plan order.
    """
    lane, batch_of = decode_lane(pipe, lanes)
    while True:
        step, b = batch_of(lane.next())
        pipe._propose(step + 1)
        yield step, b
