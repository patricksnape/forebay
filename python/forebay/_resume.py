"""Resume points: what `Pipeline.state_dict()` returns, and the plan fingerprint that checks a resume.

A plan is a function of its fields and its dataset's rows; resuming is only sound on the same function. The
fingerprint hashes every field that determines the item stream (not `rank`: a run may resume on another number
of GPUs) and the dataset's identity (its rows, by key, not its location: a moved dataset resumes, a re-indexed
or re-primed one with other rows does not)."""
from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

import numpy as np

if TYPE_CHECKING:
    from forebay import Plan


class ResumeState(TypedDict):
    """The exact resume point of a pipeline (`Pipeline.state_dict()`), as a plain dict.

    Plain values, so `torch.save` / `torch.load(weights_only=True)` and the frameworks that checkpoint data
    loaders keep it as is. Keys: `step` (the next step), `position` (where this rank's item stream stands;
    absent before the first batch), `ranks` and `rank` (the data-parallel layout it was saved under), `plan`
    (the plan's fingerprint) and `plan_fields` (a short form of each field, to name what changed when the
    fingerprint differs)."""

    step: int
    position: NotRequired[int]
    ranks: NotRequired[int]
    rank: NotRequired[int]
    plan: NotRequired[str]
    plan_fields: NotRequired[dict[str, str]]


def _canon(v: Any) -> Any:
    """A JSON-able canonical form of a plan field's value (arrays by digest)."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, enum.Enum):
        return f"{type(v).__name__}.{v.name}"
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        a = np.ascontiguousarray(v)
        return {"ndarray": str(a.dtype), "shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _canon(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {"class": type(v).__name__,
                **{f.name: _canon(getattr(v, f.name)) for f in dataclasses.fields(v) if f.init}}
    if callable(v):
        raise TypeError("forebay does not serialize Python functions")
    raise TypeError(f"cannot fingerprint a {type(v).__name__}")


def _dataset_identity(plan: Plan) -> str:
    """The dataset's rows, by key: equal for a moved copy, different for other rows or another order."""
    from forebay import row_keys
    from forebay.annotations import _fingerprint

    try:
        keys = row_keys(plan.source)
    except Exception:  # noqa: BLE001 (a source without keys: its row count, at least)
        return f"rows:{len(getattr(plan.source, 'rows', ()) or ())}:{type(plan.source).__name__}"
    return f"{len(keys)} rows, keys {_fingerprint(keys)}"


def fingerprint(plan: Plan) -> tuple[str, dict[str, str]]:
    """`(fingerprint, short form of each field)` of `plan` (see the module docs).

    Raises:
        TypeError: The plan holds a Python function (a curriculum `Order`)."""
    fields: dict[str, str] = {"dataset": _dataset_identity(plan)}
    from forebay._working import selected_rows

    for f in dataclasses.fields(plan):
        if f.name in ("source", "rank"):
            continue
        v = getattr(plan, f.name)
        if f.name == "rows" and v is not None:  # (Arrow, NumPy or list: the same membership, the same fingerprint)
            v = selected_rows(v)
        text = json.dumps(_canon(v), sort_keys=True, separators=(",", ":"))
        fields[f.name] = text if len(text) <= 120 else "sha256:" + hashlib.sha256(text.encode()).hexdigest()[:16]
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]
    return digest, fields
