"""What a pipeline's batches hold: [`Pipeline.batch_schema`][forebay.Pipeline.batch_schema].

```python
schema = pipe.batch_schema()
print(schema)  # one line per key: kind, dtype, shape, device
assert (
    schema["image"].shape == (256, 3, 224, 224)
    and schema["image"].device == "cuda:0"
)
```
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["BatchField", "BatchSchema"]


@dataclass(frozen=True)
class BatchField:
    """One key of a batch.

    Attributes:
        kind: `"array"` for an array or tensor, `"count"` for an integer such as `failures`,
            `"list"` for a list such as text, `"dict"` for a nested batch, or the value's type name.
        type: The value's type name, such as `Tensor`, `ndarray`, `Array` or `GpuTensor`.
        dtype: The element type's name, such as `float32` or `int64` (`None` when not an array).
        shape: The array's shape (`None` when not an array); a list's length as a one-element shape.
        device: Where an array lives, such as `cuda:0` or `cpu` (`None` when not an array).
    """

    kind: str
    type: str
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    device: str | None = None


def _dtype_name(dt: Any) -> str:
    s = str(dt)
    return s.removeprefix("torch.").removeprefix("dtype(").removesuffix(")").strip("'\"")


def describe(value: Any) -> BatchField:
    """The [`BatchField`][forebay.schema.BatchField] of one batch value, in any output library."""
    t = type(value).__name__
    if isinstance(value, bool):
        return BatchField("other", t)
    if isinstance(value, int):
        return BatchField("count", t)
    if isinstance(value, dict):
        return BatchField("dict", t, shape=(len(value),))
    if isinstance(value, (list, tuple)):
        return BatchField("list", t, shape=(len(value),))
    shape = getattr(value, "shape", None)
    if shape is None or not hasattr(value, "dtype"):
        return BatchField("other", t)
    device: str | None = None
    if hasattr(value, "devices") and callable(value.devices):  # (JAX)
        devs = sorted(str(d) for d in value.devices())
        device = devs[0] if len(devs) == 1 else ", ".join(devs)
    elif hasattr(value, "device"):
        d = value.device
        if isinstance(d, int):  # (forebay's tensors: the CUDA ordinal, -1 for host memory)
            device = "cpu" if d < 0 else f"cuda:{d}"
        else:
            device = str(d)
    elif t == "HostTensor" or t == "ndarray":
        device = "cpu"
    return BatchField("array", t, _dtype_name(value.dtype), tuple(int(s) for s in shape), device)


class BatchSchema(Mapping[str, BatchField]):
    """The keys of a batch and what each holds, as `{key: BatchField}`.

    Printing it gives one line per key. It describes one batch: with aspect buckets, short-edge
    canvases or the last batch of a `Last.PARTIAL` epoch, other batches can differ in shape.
    """

    def __init__(self, fields: Mapping[str, BatchField], step: int) -> None:
        self._fields = dict(fields)
        #: The step the batch described was.
        self.step = step

    def __getitem__(self, key: str) -> BatchField:
        return self._fields[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._fields)

    def __len__(self) -> int:
        return len(self._fields)

    def __str__(self) -> str:
        w = max([len(k) for k in self._fields] + [3])
        lines = [f"{'key':{w}}  {'kind':5}  {'type':9}  {'dtype':9}  {'shape':20}  device"]
        for k, f in self._fields.items():
            shape = "" if f.shape is None else str(f.shape)
            lines.append(
                (
                    f"{k:{w}}  {f.kind:5}  {f.type:9}  {f.dtype or '':9}  "
                    f"{shape:20}  {f.device or ''}"
                ).rstrip()
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"BatchSchema(step={self.step}, {self._fields!r})"
