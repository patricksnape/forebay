"""What each batch key means, declared by the pipeline that delivers it.

Each output declares how one sample is cut from it (its slicing), its dtype where the pipeline fixes
it, where it lives (host metadata or the output device), whether its values come with a null mask,
and which output its offsets index. `Pipeline.item_at` cuts a sample by these declarations, and
`validate` checks a delivered batch against them. A key no declaration covers is cut as a per-sample
array when its length is the batch's, and left out of a sample otherwise.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from forebay.options import DType


class Slicing(enum.Enum):
    """How one sample is cut from an output."""

    SAMPLE = "sample"
    """The first axis indexes the samples: a sample's value is `value[slot]`."""
    OFFSETS = "offsets"
    """Offsets into another output's samples flattened end to end. With a `span`, every sample has
    `span` elements and may hold several segments (`cu_seqlens`): a sample's offsets are those
    within its own span, rebased to start at 0. Without one, there are `B + 1` offsets, one segment
    per sample (a `RAGGED` output's): a sample's offsets are `[0, its rows]`."""
    RAGGED = "ragged"
    """Every sample's rows concatenated along the first axis, with `B + 1` offsets in the output
    `offsets` names: a sample's value is `value[offsets[slot]:offsets[slot + 1]]`."""
    LONGEST = "longest"
    """The longest segment of an `OFFSETS` output (`max_seqlen`): a sample's is the longest of its
    own segments."""
    BATCH = "batch"
    """One value for the whole batch (a count such as `failures`): not part of a sample."""


class Place(enum.Enum):
    """Where an output lives."""

    HOST = "host"
    """Host metadata (NumPy)."""
    OUTPUT = "output"
    """The pipeline's output device."""


@dataclass(frozen=True)
class Output:
    """The declaration of one batch key.

    Attributes:
        slicing: How a sample is cut from it.
        dtype: Its element type, where the pipeline fixes it (`None`: the dataset's or the stage's).
        place: Where it lives.
        null_mask: The key of its null mask, for values with nulls.
        null_value: The value at each null (`Fields(missing=)`; False for bools).
        mask_of: For a null mask, the key whose nulls it marks.
        of: For `OFFSETS`, the output whose samples the offsets index; for `LONGEST`, the `OFFSETS`
            output.
        span: For `OFFSETS`, the elements of one sample in the flattened axis (`None`: one segment
            per sample).
        offsets: For `RAGGED`, the key of its offsets."""

    slicing: Slicing
    dtype: DType | None = None
    place: Place = Place.HOST
    null_mask: str | None = None
    null_value: int = 0
    mask_of: str | None = None
    of: str | None = None
    span: int | None = None
    offsets: str | None = None


_INFERRED_SAMPLE = Output(Slicing.SAMPLE)
_INFERRED_BATCH = Output(Slicing.BATCH)


def _host(v: Any) -> Any:
    if hasattr(v, "detach"):
        return v.detach().cpu().numpy()
    return np.asarray(v)


def _dtype_name(v: Any) -> str:
    return str(v.dtype).removeprefix("torch.")


def output_of(outputs: Mapping[str, Output], key: str, value: Any, n: int) -> Output:
    """The declaration of `key`, or one inferred from its value if undeclared (`n`: samples)."""
    o = outputs.get(key)
    if o is not None:
        return o
    per = (
        not isinstance(value, (str, bytes, int, float))
        and hasattr(value, "__len__")
        and len(value) == n
    )
    return _INFERRED_SAMPLE if per else _INFERRED_BATCH


def sample_of(outputs: Mapping[str, Output], batch: Mapping[str, Any], slot: int) -> dict[str, Any]:
    """Sample `slot` of `batch`, each key cut by its declaration."""
    n = len(batch["position"])
    item: dict[str, Any] = {}
    longest: list[tuple[str, Output]] = []
    for k, v in batch.items():
        o = output_of(outputs, k, v, n)
        if o.slicing is Slicing.SAMPLE:
            item[k] = v[slot]
        elif o.slicing is Slicing.OFFSETS and o.span is None:
            item[k] = v[slot : slot + 2] - v[slot]
        elif o.slicing is Slicing.OFFSETS:
            span = o.span
            assert span is not None
            a, b = slot * span, (slot + 1) * span
            # Each sample starts a segment: a and b are offsets.
            item[k] = v[(v >= a) & (v <= b)] - a
        elif o.slicing is Slicing.RAGGED:
            assert o.offsets is not None
            off = _host(batch[o.offsets])
            item[k] = v[int(off[slot]) : int(off[slot + 1])]
        elif o.slicing is Slicing.LONGEST:
            longest.append((k, o))
    for k, o in longest:
        own = item.get(o.of or "")
        item[k] = int((own[1:] - own[:-1]).max()) if own is not None and len(own) > 1 else 0
    return item


def validate(outputs: Mapping[str, Output], batch: Mapping[str, Any]) -> list[str]:
    """What in `batch` disagrees with its declarations (empty when nothing does)."""
    n = len(batch["position"])
    bad: list[str] = []
    for k, o in outputs.items():
        if k not in batch:
            # Batch counts and null masks may be absent: lanes report them only when they have them.
            if o.slicing is not Slicing.BATCH and o.mask_of is None:
                bad.append(f"{k}: declared, not delivered")
            continue
        v = batch[k]
        if o.slicing is Slicing.BATCH:
            if not isinstance(v, int):
                bad.append(f"{k}: a batch-wide count, delivered as {type(v).__name__}")
            continue
        if o.slicing is Slicing.LONGEST:
            continue
        if o.dtype is not None and _dtype_name(v) != o.dtype.value:
            bad.append(f"{k}: dtype {_dtype_name(v)}, declared {o.dtype.value}")
        if o.slicing is Slicing.SAMPLE and len(v) != n:
            bad.append(f"{k}: {len(v)} samples in a batch of {n}")
        if o.slicing is Slicing.RAGGED:
            off = batch.get(o.offsets or "")
            if off is None:
                bad.append(f"{k}: ragged, its offsets {o.offsets!r} not delivered")
            elif len(v) != int(_host(off)[-1]):
                bad.append(f"{k}: {len(v)} rows, its offsets end at {int(_host(off)[-1])}")
        if o.slicing is Slicing.OFFSETS and o.span is None:
            cu = _host(v).astype(np.int64)
            if len(cu) != n + 1 or cu[0] != 0 or (np.diff(cu) < 0).any():
                bad.append(f"{k}: not {n + 1} offsets increasing from 0")
        elif o.slicing is Slicing.OFFSETS:
            cu = _host(v).astype(np.int64)
            assert o.span is not None
            # A rank with no sample in a partial epoch's last step.
            if n == 0:
                if cu.any():
                    bad.append(f"{k}: offsets in an empty batch")
            elif len(cu) < 2 or cu[0] != 0 or cu[-1] != n * o.span or (np.diff(cu) <= 0).any():
                bad.append(f"{k}: offsets are not increasing from 0 to {n * o.span}")
            elif not np.isin(np.arange(n + 1) * o.span, cu).all():
                bad.append(f"{k}: a segment crosses a sample's boundary")
        if o.null_mask is not None:
            mask = batch.get(o.null_mask)
            if mask is not None:
                m = _host(mask)
                if m.dtype != np.bool_ or len(m) != n:
                    bad.append(f"{o.null_mask}: not a bool mask of {n} samples")
                elif o.slicing is Slicing.RAGGED:
                    rows = np.diff(_host(batch[o.offsets or ""]).astype(np.int64))
                    if rows[m].any():
                        bad.append(f"{k}: rows at a null")
                elif (_host(v)[m] != o.null_value).any():
                    bad.append(f"{k}: a value other than {o.null_value} at a null")
    for k, o in outputs.items():
        if o.slicing is Slicing.LONGEST and o.of is not None and k in batch and o.of in batch:
            longest = int(np.diff(_host(batch[o.of]).astype(np.int64)).max(initial=0))
            if int(batch[k]) != longest:
                bad.append(f"{k}: {batch[k]}, the longest segment of {o.of} is {longest}")
    return bad
