"""Build a forebay dataset from an existing data loader: `forebay.index.from_loader`.

A custom `Dataset` (or any indexable or iterable of samples) runs once, and each sample's values are written to a
forebay dataset under a schema you give: tensors, images, bytes, numbers and strings. Training then reads the
written dataset with forebay's lanes and stages, at their speed. Only the deterministic part of the loader belongs
here (reading and decoding): random augmentation would be frozen into the data, so it moves to forebay's
transforms, a `.map` or a `.python` stage drawing from `forebay.random.Random`.

```python
import forebay
from forebay import writer

indexed = forebay.index.from_loader("data/scans", MyScans(root), schema={
    "volume": writer.Tensor(forebay.DType.FLOAT32, (None, 256, 256)),   # a ragged first dimension
    "label": "int64",
})
```
"""

from __future__ import annotations

import os
import random as _random
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from forebay import writer
from forebay._paths import location
from forebay.tools import _manifest as M
from forebay.tools._indexed import Indexed, indexed

#: Samples written per call of the writer.
_BATCH = 256


def _identity(x: Any) -> Any:  # (the DataLoader's collate: a module-level function, picklable for its workers)
    return x


def _record(sample: Any, names: Sequence[str] | None, schema: Mapping[str, Any], where: str) -> dict[str, Any]:
    """A sample as `{column: value}`: a mapping as it is, or a tuple / list by `names`."""
    if isinstance(sample, Mapping):
        rec = dict(sample)
    elif isinstance(sample, (tuple, list)):
        if names is None:
            raise ValueError(f"from_loader: {where} is a {type(sample).__name__}: give names= for its values")
        if len(sample) != len(names):
            raise ValueError(f"from_loader: {where} has {len(sample)} values for names {list(names)}")
        rec = dict(zip(names, sample))
    else:
        raise ValueError(f"from_loader: {where} is a {type(sample).__name__}: a dict, or a tuple with names=")
    missing, extra = set(schema) - set(rec), set(rec) - set(schema)
    if missing or extra:
        raise ValueError(f"from_loader: {where} has no {sorted(missing)} and unknown {sorted(extra)}: the schema "
                         "names every value a sample has")
    return rec


def _encoded(rec: Mapping[str, Any], schema: Mapping[str, Any], where: str) -> dict[str, Any]:
    """Return a record's values as the writer stores them.

    Blob columns (tensors, images, bytes) become bytes, the rest NumPy values.

    Raises:
        ValueError: A value does not fit its column (the message names `where`)."""
    out: dict[str, Any] = {}
    for c, t in schema.items():
        try:
            if isinstance(t, writer._BLOB_TYPES):
                out[c] = writer._blob_value(c, t, rec[c])
            else:
                v = writer._array(c, rec[c])
                out[c] = v.item() if v.ndim == 0 else v
        except (ValueError, TypeError) as e:
            raise ValueError(f"from_loader: {e} ({where})") from None
    return out


def _rng_states() -> dict[str, Any]:
    """The process's global generators' states (torch's when torch is imported)."""
    states: dict[str, Any] = {"random": _random.getstate(), "numpy.random": np.random.get_state()[1].tobytes()}
    torch = sys.modules.get("torch")
    if torch is not None:
        states["torch"] = torch.random.get_rng_state().numpy().tobytes()
    return states


def _moved(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    return [k for k in before if before[k] != after.get(k)]


def _differs(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    return [c for c in a if not (a[c] == b[c] if not isinstance(a[c], np.ndarray) else np.array_equal(a[c], b[c]))]


def _check_map(loader: Any, n: int, count: int, names: Sequence[str] | None, schema: Mapping[str, Any]) -> None:
    """Call `count` samples twice and compare their values.

    Raises:
        ValueError: A sample's values differ between the two calls."""
    for i in sorted({int(x) for x in np.linspace(0, n - 1, min(count, n))}):
        before = _rng_states()
        a = _encoded(_record(loader[i], names, schema, f"sample {i}"), schema, f"sample {i}")
        moved = _moved(before, _rng_states())
        b = _encoded(_record(loader[i], names, schema, f"sample {i}"), schema, f"sample {i}")
        diff = _differs(a, b)
        if diff:
            hint = f"; the global generators of {moved} moved while it ran" if moved else ""
            raise ValueError(f"from_loader: sample {i} gives other values for {diff} when asked again{hint}. "
                             "Random augmentation would be frozen into the dataset: write the deterministic part "
                             "(reading, decoding) and apply the random part when training (forebay's transforms, a "
                             ".map, or .python with forebay.random.Random)")


def _check_iter(loader: Iterable[Any], count: int, key: str | None, names: Sequence[str] | None,
                schema: Mapping[str, Any]) -> None:
    """Read the first `count` samples of two passes and compare them, matched by `key` (else by order).

    Raises:
        ValueError: The second pass yields nothing, or a sample's values differ between the passes."""
    def first(where: str) -> list[dict[str, Any]]:
        out = []
        for j, s in zip(range(count), iter(loader)):
            out.append(_encoded(_record(s, names, schema, f"{where} sample {j}"), schema, f"{where} sample {j}"))
        return out

    a, b = first("pass 1"), first("pass 2")
    if a and not b:
        raise ValueError("from_loader: the loader yields nothing a second time, so it cannot be checked: pass "
                         "deterministic=True if its samples carry no random augmentation")
    if key is not None:
        by_key = {s[key]: s for s in b}
        pairs = [(s, by_key.get(s[key])) for s in a]
    else:
        pairs = list(zip(a, b))
    for j, (x, y) in enumerate(pairs):
        if y is None:
            assert key is not None  # (only a key's match can be missing)
            raise ValueError(f"from_loader: key {x[key]!r} of the first pass is not among the second pass's first "
                             f"{count} samples: pass deterministic=True if the order alone differs")
        diff = _differs(x, y)
        if diff:
            raise ValueError(f"from_loader: sample {j} gives other values for {diff} on a second pass. Random "
                             "augmentation would be frozen into the dataset: write the deterministic part and apply "
                             "the random part when training")


def _samples(loader: Any, mapped: bool, workers: int) -> Iterator[Any]:
    """The loader's samples in order: in `workers` processes through torch's DataLoader, or here."""
    if workers > 0:
        from torch.utils.data import DataLoader

        yield from DataLoader(loader, batch_size=None, shuffle=False, num_workers=workers, collate_fn=_identity)
    elif mapped:
        for i in range(len(loader)):
            yield loader[i]
    else:
        yield from loader


def from_loader(dataset_uri: str, loader: Any, schema: Mapping[str, Any], names: Sequence[str] | None = None,
                key: str | None = None, workers: int = 0, check: int = 8, deterministic: bool = False,
                overwrite: bool = False) -> Indexed:
    """Write every sample of an existing loader to a forebay dataset, and index it.

    `loader` is a map-style dataset (`len` and integer indexing, such as a torch `Dataset`) or any iterable of
    samples. A sample is a dict of the schema's columns, or a tuple / list of them in the order of `names`.
    Before writing, the first samples are checked for randomness: a map-style sample is read twice, an iterable is
    read from the start twice, and values that differ refuse the build (random augmentation belongs in training,
    not in the data). Rows are written in the loader's order; a row's key (`id`) is its index, or its `key` value.

    Args:
        dataset_uri: Where to write the dataset (a directory or `s3://` prefix).
        loader: The samples.
        schema: Each column's type ([`forebay.writer`][forebay.writer]): `writer.Tensor(dtype, shape)`,
            `writer.Image()`, `writer.Blob()` (bytes), `writer.List(dtype)`, a NumPy dtype or `str`. Values that do
            not fit their column raise, naming the sample.
        names: The columns of a tuple or list sample, in order.
        key: A column whose values name the samples: the rows' keys, and how two passes over an iterable are
            matched in the check.
        workers: Read the samples in this many processes (through torch's DataLoader, in order). For an iterable,
            the iterable must split its samples between workers itself.
        check: How many samples the randomness check reads twice. 0: none.
        deterministic: Skip the check (for an iterable that cannot be read twice).
        overwrite: Replace a dataset already at `dataset_uri`.

    Returns:
        An `Indexed`: the written dataset as `.dataset`, ready for `forebay.Plan`.

    Raises:
        ValueError: A sample's values differ between two reads, do not match the schema, or the schema has an `id`
            column without `key="id"`."""
    dataset_uri = location(dataset_uri)
    if "id" in schema and key != "id":
        raise ValueError("from_loader: the schema's 'id' column would be the rows' keys: pass key='id', or rename it")
    mapped = hasattr(loader, "__len__") and hasattr(loader, "__getitem__")
    if check and not deterministic:
        if mapped:
            _check_map(loader, len(loader), check, names, schema)
        else:
            _check_iter(loader, check, key, names, schema)
    # (the samples are encoded here, one by one, so an error names its sample: the writer stores bytes)
    cols: dict[str, Any] = {c: writer.Blob() if isinstance(t, writer._BLOB_TYPES) else t for c, t in schema.items()}
    kinds = {c: k for c, t in schema.items() if (k := writer._kind_of(t)) is not None}
    if key is None:
        cols["id"] = str
    out = dataset_uri if "://" in dataset_uri else os.path.abspath(dataset_uri)
    rows = 0
    with writer.Writer(out, cols, overwrite=overwrite, builder="forebay.index.from_loader", kinds=kinds) as w:
        batch: dict[str, list[Any]] = {c: [] for c in cols}
        for i, s in enumerate(_samples(loader, mapped, workers)):
            rec = _encoded(_record(s, names, schema, f"sample {i}"), schema, f"sample {i}")
            for c in schema:
                batch[c].append(rec[c])
            if key is None:
                batch["id"].append(str(i))
            rows = i + 1
            if rows % _BATCH == 0:
                w.write(batch)
                batch = {c: [] for c in cols}
        if rows % _BATCH:
            w.write(batch)
    if rows == 0:
        raise ValueError("from_loader: the loader has no samples")
    return indexed(out, M.manifest_path(os.path.join(out, "_forebay")), rows, tuple(cols), None, None)
