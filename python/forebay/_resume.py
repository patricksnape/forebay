"""Resume points: what `Pipeline.state_dict()` returns, and the plan fingerprint that checks a resume.

A plan is a function of its fields and its dataset's rows; resuming is only sound on the same function. The
fingerprint is a versioned digest (`FORMAT`) of every field that determines the item stream (not `world_size` or
`rank`: a run may resume on another number of GPUs), the dataset's identity (its rows, by key, not its location: a
moved dataset resumes, a re-indexed or re-primed one with other rows does not) and the values of the attributes the
plan samples by (those `where` names, and those its weights, batch rule and units read: the same rows with other
labels do not resume). A pipeline adds the settings of its own that choose what a step's samples hold: a token
pipeline's window length, document boundaries, packing, FIM and loss mask; the image, audio and video engines' bucket
mappings; an audio engine's budget and clip length; a `.python` stage's failure policy. Runtime tuning
(`forebay.Tuning`) is in none of them: it never changes the data, so a state resumes under any tuning.

Each field belongs to one of the parts of a plan named in `PARTS`, which a refused resume reports."""

from __future__ import annotations

import ast
import dataclasses
import enum
import hashlib
import json
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

import numpy as np

if TYPE_CHECKING:
    from forebay import Plan


#: The version of the fingerprint's digest: a state saved under another version is refused.
FORMAT = 2


class Part(enum.Enum):
    """The parts of a plan that a fingerprint binds, as a refused resume names them."""

    DATASET = "the dataset's rows"
    SAMPLING = "the sampling rules"
    BUCKETS = "the bucket mapping"
    COSTS = "the batch costs"
    LIMITS = "the batch limits"
    TAIL = "the epoch tail policy"
    FAILURES = "the failure policy"


#: The part each fingerprint field belongs to (a field not listed is a sampling rule).
PARTS: dict[str, Part] = {
    "format": Part.SAMPLING,
    "dataset": Part.DATASET,
    "sampled_by": Part.DATASET,
    "global_batch_size": Part.LIMITS,
    "audio_max_seconds": Part.LIMITS,
    "last": Part.TAIL,
    "image_buckets": Part.BUCKETS,
    "audio_buckets": Part.BUCKETS,
    "video_buckets": Part.BUCKETS,
    "audio_budget": Part.COSTS,
    "failures": Part.FAILURES,
}


def part_of(field: str) -> Part:
    """The part of a plan fingerprint field `field` belongs to."""
    return PARTS.get(field, Part.SAMPLING)


class ResumeState(TypedDict):
    """The exact resume point of a pipeline (`Pipeline.state_dict()`), as a plain dict.

    Plain values, so `torch.save` / `torch.load(weights_only=True)` and the frameworks that checkpoint data
    loaders keep it as is. Keys: `step` (the next step), `position` (where this rank's item stream stands;
    absent before the first batch), `ranks` and `rank` (the data-parallel layout it was saved under), `format`
    (the version of the plan fingerprint), `plan` (the plan's fingerprint), `plan_fields` (a short form of each
    field, to name what changed when the fingerprint differs) and `data` (for a forebay manifest: the manifest
    version's rows and locations, as the iterator that saved the state read them)."""

    step: int
    format: NotRequired[int]
    position: NotRequired[int]
    ranks: NotRequired[int]
    rank: NotRequired[int]
    plan: NotRequired[str]
    plan_fields: NotRequired[dict[str, str]]
    data: NotRequired[str]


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
        return {
            "ndarray": str(a.dtype),
            "shape": list(a.shape),
            "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
        }
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _canon(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {
            "class": type(v).__name__,
            **{f.name: _canon(getattr(v, f.name)) for f in dataclasses.fields(v) if f.init},
        }
    if callable(v):
        raise TypeError("forebay does not serialize Python functions")
    raise TypeError(f"cannot fingerprint a {type(v).__name__}")


def _dataset_identity(plan: Plan) -> str:
    """The dataset's rows, by key: equal for a moved copy, different for other rows or another order.

    A manifest records the digest when it is written (`row_key_digest`); a manifest without row keys stands in its
    data's identity (`data_identity`); other sources hash their keys here."""
    from forebay import row_keys
    from forebay.annotations import _fingerprint
    from forebay.tools import _manifest as M

    uri = getattr(plan.dataset, "uri", None)
    if isinstance(uri, str):
        try:
            recorded = M.read_meta(
                M.manifest_path(
                    uri.rstrip("/") + "/_forebay", getattr(plan.dataset, "endpoint", None)
                ),
                getattr(plan.dataset, "endpoint", None),
            ).get("row_keys")
        except (FileNotFoundError, OSError, ValueError):
            recorded = None
        if recorded:
            return str(recorded)
        # (a manifest whose rows have no keys: its data's identity, from the version's member index, rather than
        # every row read to hash what would stand in for keys)
        data = data_identity(plan)
        if data is not None:
            return f"data:{data}"
    try:
        keys = row_keys(plan.dataset)
    except Exception:  # noqa: BLE001 (a source without keys: its row count, at least)
        return f"rows:{len(getattr(plan.dataset, 'rows', ()) or ())}:{type(plan.dataset).__name__}"
    return f"{len(keys)} rows, keys {_fingerprint(keys)}"


def _sampled_by(plan: Plan) -> tuple[set[str], set[str]]:
    """`(attributes, interval annotation sets)` the plan's sampling reads.

    The names in `where`, the `attr` of its weight terms and batch rule (a rule without one groups by `label`),
    and the interval sets its units cut."""
    names: set[str] = set()
    sets: set[str] = set()
    if plan.where:
        names |= {
            n.id for n in ast.walk(ast.parse(plan.where, mode="eval")) if isinstance(n, ast.Name)
        }

    def walk(v: object) -> None:
        if isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif dataclasses.is_dataclass(v) and not isinstance(v, type):
            for f in dataclasses.fields(v):
                x = getattr(v, f.name)
                if f.name == "attr":
                    names.add(x if isinstance(x, str) else "label")
                elif f.name in ("set", "within") and isinstance(x, str):
                    sets.add(x)
                else:
                    walk(x)

    walk(plan.weights)
    walk(plan.rule)
    walk(plan.units)
    return names, sets


def _values_digest(h: Any, v: object) -> None:
    """Feed a column's values into the hash `h` (arrays by their bytes, Python objects by their JSON)."""
    a = np.asarray(v) if not isinstance(v, np.ndarray) else v
    if isinstance(a, np.ma.MaskedArray):  # (nulls: the mask too)
        h.update(b"null" + np.ascontiguousarray(np.ma.getmaskarray(a)).tobytes())
        a = np.ma.getdata(a)
    if a.dtype != object:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())
    else:
        h.update(json.dumps(a.tolist(), sort_keys=True, default=str).encode())


def _sampling_identity(plan: Plan) -> str | None:
    """A digest of the values of the attributes the plan samples by (see `_sampled_by`); None when it reads none."""
    names, sets = _sampled_by(plan)
    if not names and not sets:
        return None
    from forebay.annotations import attributes

    try:
        attrs = attributes(plan.dataset)
    except (
        FileNotFoundError,
        KeyError,
    ):  # (no attribute table: the sampling reads only the manifest's labels)
        return None
    h = hashlib.sha256()
    for n in sorted(names):
        if n in attrs:
            h.update(n.encode() + b"\0")
            _values_digest(h, attrs[n])
            if n in attrs.names:  # (a category's codes mean its names)
                _values_digest(h, np.asarray(attrs.names[n], dtype=object))
    for name in sorted(sets):
        cols = attrs.intervals.get(name)
        if cols is not None:
            h.update(f"intervals:{name}".encode() + b"\0")
            for c in sorted(cols):
                h.update(c.encode() + b"\0")
                _values_digest(h, cols[c])
    return h.hexdigest()[:32]


#: The members of a manifest version that say which bytes each row is (annotation sets and kind corrections are not).
_DATA_MEMBERS = (
    "rows.arrow",
    "objects.arrow",
    "text.arrow",
    "fragments.arrow",
    "groups.arrow",
    "index.arrow",
)


def data_identity(plan: Plan) -> str | None:
    """The identity of the rows' data in the plan's current manifest version, or None for other sources.

    A digest of the CRC-32 and length of each member that places the rows' bytes, as the version stores them,
    and of the files' sizes and modification times the version recorded (a local dataset): equal for a copy, the
    same version, or a later version that only added annotations; different after an index again over changed
    files. Only the version's member index and metadata are read."""
    from forebay import Dataset
    from forebay import _forebay
    from forebay.options import SourceKind
    from forebay.tools import _manifest as M

    src = plan.dataset
    if not (isinstance(src, Dataset) and src.kind is SourceKind.MANIFEST):
        return None
    ep = src.endpoint
    try:
        version = M.manifest_path(src._root.rstrip("/") + "/_forebay", ep)
    except (FileNotFoundError, OSError, ValueError):
        return None
    members = sorted(
        f"{n}:{size}:{crc:08x}"
        for n, _, size, crc in _forebay.penstock_index(version, ep)
        if n in _DATA_MEMBERS or n.startswith("index/")
    )
    # (and the files the rows point at, when the version recorded them: rewritten in place, same names and sizes)
    members.append(f"files:{M.read_meta(version, ep).get('files') or ''}")
    return hashlib.sha256("\n".join(members).encode()).hexdigest()[:16]


def fingerprint(plan: Plan, pipeline: dict[str, Any] | None = None) -> tuple[str, dict[str, str]]:
    """`(fingerprint, short form of each field)` of `plan` (see the module docs).

    Args:
        plan: The plan.
        pipeline: The pipeline's own fields that choose what a step's samples hold, by name.

    Raises:
        TypeError: The plan holds a Python function (a curriculum `Order`)."""
    fields: dict[str, str] = {"format": str(FORMAT), "dataset": _dataset_identity(plan)}
    sampled = _sampling_identity(plan)
    if sampled is not None:
        fields["sampled_by"] = sampled
    from forebay._working import selected_rows

    values: dict[str, Any] = {}
    for f in dataclasses.fields(plan):
        if f.name in ("dataset", "world_size", "rank"):
            continue
        v = getattr(plan, f.name)
        if (
            f.name == "rows" and v is not None
        ):  # (Arrow, NumPy or list: the same membership, the same fingerprint)
            v = selected_rows(v)
        values[f.name] = v
    values.update(pipeline or {})
    for name, v in values.items():
        text = json.dumps(_canon(v), sort_keys=True, separators=(",", ":"))
        fields[name] = (
            text if len(text) <= 120 else "sha256:" + hashlib.sha256(text.encode()).hexdigest()[:16]
        )
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]
    return digest, fields
