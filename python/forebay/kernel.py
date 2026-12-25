"""Run your own Triton kernels as pipeline stages with [`Pipeline.kernel`][forebay.Pipeline.kernel].

Write the Triton function as usual. Then declare, with a [`Kernel`][forebay.kernel.Kernel], what
each of its parameters is bound to:

```python
@triton.jit
def brighten(x, out, n, gain, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(out + i, tl.load(x + i, mask=m) * gain, mask=m)


pixels = forebay.kernel.numel("image")
brighten_images = forebay.kernel.Kernel(
    brighten,
    args={
        "x": forebay.kernel.In("image"),
        "out": forebay.kernel.Out(
            "bright", forebay.DType.FLOAT32, forebay.kernel.like("image")
        ),
        "n": pixels,
        "gain": 1.5,
    },
    grid=(forebay.kernel.cdiv(pixels, 1024),),
    constexprs={"BLOCK": 1024},
)
pipe = pipe.kernel(brighten_images)  # adds batch["bright"]
```

forebay compiles the kernel once for each data type and GPU, caches it on disk, and launches it for
every batch without running Python.

## Bindings

Bind every parameter that is not a `tl.constexpr`:

| binding | the kernel receives |
|---|---|
| [`forebay.kernel.In(column)`][forebay.kernel.In] | a batch column, or an earlier output |
| [`forebay.kernel.Out(...)`][forebay.kernel.Out] | a new column, which forebay allocates |
| a NumPy array | a pointer to a constant table, uploaded once |
| an `int`, or an expression such as [`numel`][forebay.kernel.numel] or `dim` | an `int32` |
| [`forebay.kernel.i64(...)`][forebay.kernel.i64] | an `int64` |
| a `float` | a `float32` |
| `forebay.kernel.DRAWS` | a pointer to the samples' draw keys, `int64`, one per sample |
| `forebay.kernel.SEED` | the plan's seed, `int64` |

Shapes, numbers and grids can depend only on the shapes of the inputs and on the batch size. Use
[`Pipeline.map`][forebay.Pipeline.map] for anything that needs Python for each batch.

## Several kernels and random numbers

Kernels in one stage run in order, and can read the outputs of earlier ones. Set `keep=False` on an
output that the batch does not need. For random numbers, bind `DRAWS` and call
`forebay.kernels.rand.uniform(draw, op, k)` in the kernel. The numbers are then the same after a
resume and on any number of GPUs.

## Machines without a compiler

List the data types in `Kernel(variants=)`, build the kernels ahead of time with
`forebay.kernels.bundle`, and ship the directory. On the other machines,
`forebay.kernels.cache(dir, compile=False)` loads from it, and a kernel that is missing raises
`KernelNotCached`."""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import numpy.typing as npt

from forebay._once import locked
from forebay._typing import Array, Batch, NDArray
from forebay.random import batch_draws
from forebay.options import DType, DTypeArg, dtype_of

if TYPE_CHECKING:
    from forebay import _forebay as F

#: Rust DType names -> Triton pointer element types / the short names kernel variants use.
_TT: dict[str, str] = {
    "float32": "fp32",
    "float16": "fp16",
    "bfloat16": "bf16",
    "float64": "fp64",
    "uint8": "u8",
    "bool": "u8",
    "int16": "i16",
    "uint16": "u16",
    "int32": "i32",
    "int64": "i64",
}
_SHORT: dict[str, str] = {
    "float32": "f32",
    "float16": "f16",
    "bfloat16": "bf16",
    "float64": "f64",
    "uint8": "u8",
    "bool": "u8",
    "int16": "i16",
    "uint16": "u16",
    "int32": "i32",
    "int64": "i64",
}

#: A compiled kernel (aot.compile_fn): launch metadata, "cubin" (bytes), "ptx" (str) and
#: "source" ("cached" / "compiled" / "ptx"), kept as JSON.
Compiled: TypeAlias = dict[str, Any]

#: One postfix step of an expression: (kind, column, axis, value).
_Op: TypeAlias = tuple[str, str | None, int, int]


# Expressions over the inputs' shapes (evaluated in Rust per batch).


class Expr:
    """An integer expression over a kernel's input shapes, evaluated in Rust for every batch.

    Build one from [`dim`][forebay.kernel.dim], [`numel`][forebay.kernel.numel] and
    [`samples`][forebay.kernel.samples], integers, the operators `+`, `-`, `*` and `//`, and the
    functions [`cdiv`][forebay.kernel.cdiv], [`minimum`][forebay.kernel.minimum] and
    [`maximum`][forebay.kernel.maximum]. An expression can then stand for a kernel argument, an
    entry of the launch grid or an entry of an output's shape.

    ```python
    n = forebay.kernel.numel("image")
    grid = (forebay.kernel.cdiv(n, 1024),)
    ```

    Args:
        ops: The expression's steps in postfix order, as `(kind, column, axis, value)`. Build
            expressions with the functions above rather than writing these.
    """

    __slots__ = ("ops",)

    ops: tuple[_Op, ...]

    def __init__(self, ops: Iterable[_Op]) -> None:
        self.ops = tuple(ops)

    def _bin(self, other: ExprLike, kind: str, rev: bool = False) -> Expr:
        a, b = (_expr(other), self) if rev else (self, _expr(other))
        return Expr(a.ops + b.ops + ((kind, None, 0, 0),))

    def __add__(self, o: ExprLike) -> Expr:
        return self._bin(o, "Add")

    def __radd__(self, o: ExprLike) -> Expr:
        return self._bin(o, "Add", True)

    def __sub__(self, o: ExprLike) -> Expr:
        return self._bin(o, "Sub")

    def __rsub__(self, o: ExprLike) -> Expr:
        return self._bin(o, "Sub", True)

    def __mul__(self, o: ExprLike) -> Expr:
        return self._bin(o, "Mul")

    def __rmul__(self, o: ExprLike) -> Expr:
        return self._bin(o, "Mul", True)

    def __floordiv__(self, o: ExprLike) -> Expr:
        return self._bin(o, "Div")

    def __rfloordiv__(self, o: ExprLike) -> Expr:
        return self._bin(o, "Div", True)

    def columns(self) -> set[str]:
        """The input columns the expression reads."""
        return {c for _, c, _, _ in self.ops if c is not None}

    def __repr__(self) -> str:
        return f"Expr({list(self.ops)})"


ExprLike: TypeAlias = Expr | int | np.integer[Any]


def _expr(x: object) -> Expr:
    if isinstance(x, Expr):
        return x
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return Expr((("Const", None, 0, int(x)),))
    raise TypeError(f"kernel expression: an int or forebay.kernel expression, got {x!r}")


def dim(column: str, axis: int) -> Expr:
    """Column `column`'s size along `axis`.

    Args:
        column: An input batch column.
        axis: The axis; negative counts from the end.
    """
    return Expr((("Dim", column, int(axis), 0),))


def numel(column: str) -> Expr:
    """Column `column`'s element count (the product of its dims)."""
    return Expr((("Numel", column, 0, 0),))


def samples() -> Expr:
    """The batch's sample count (its draw keys)."""
    return Expr((("Samples", None, 0, 0),))


def cdiv(a: ExprLike, b: ExprLike) -> Expr:
    """Ceiling division of `a` by `b`: the number of `b`-sized blocks that cover `a`."""
    return _expr(a)._bin(b, "Cdiv")


def minimum(a: ExprLike, b: ExprLike) -> Expr:
    """The smaller of `a` and `b`."""
    return _expr(a)._bin(b, "Min")


def maximum(a: ExprLike, b: ExprLike) -> Expr:
    """The larger of `a` and `b`."""
    return _expr(a)._bin(b, "Max")


@dataclass(frozen=True)
class i64:
    """An expression passed as `int64` (a bare expression or int is `int32`, checked to fit).

    Args:
        expr: The expression or int.
    """

    expr: ExprLike


@dataclass(frozen=True)
class Dims:
    """In an output shape: column `column`'s dims `[start, stop)`, spliced in.

    Args:
        column: An input batch column.
        start: The first dim; negative counts from the end.
        stop: One past the last dim; `None` goes to the end.
    """

    column: str
    start: int = 0
    stop: int | None = None


def dims(column: str, start: int = 0, stop: int | None = None) -> Dims:
    """Use the dimensions `[start, stop)` of an input column as entries of an output's shape.

    Args:
        column: An input batch column.
        start: The first dimension. A negative value counts from the end.
        stop: One past the last dimension. `None` runs to the end.

    Returns:
        A [`Dims`][forebay.kernel.Dims], usable among the entries of an
        [`Out`][forebay.kernel.Out]'s `shape`, as in
        `shape=(forebay.kernel.dims("image", 0, 2), 3)`.
    """
    return Dims(column, start, stop)


def like(column: str) -> tuple[Dims]:
    """An output shape equal to column `column`'s.

    Args:
        column: An input batch column.
    """
    return (Dims(column),)


@dataclass(frozen=True)
class DTypeLike:
    """An output dtype that follows an input column's.

    [`dtype_like`][forebay.kernel.dtype_like] makes one.

    Args:
        column: An input batch column.
    """

    column: str


def dtype_like(column: str) -> DTypeLike:
    """An output dtype equal to input column `column`'s (the variant's).

    Args:
        column: An input batch column.
    """
    return DTypeLike(column)


def _wire(d: DType | DTypeLike) -> str:
    """A DType / DTypeLike as the declaration's dtype name ("{column}" for dtype_like)."""
    return "{" + d.column + "}" if isinstance(d, DTypeLike) else d.value


# Bindings and the declaration.


@dataclass(frozen=True, init=False)
class In:
    """A batch column (or an earlier launch's output) as the kernel's pointer argument.

    Args:
        column: The batch column to read, or an [`Out`][forebay.kernel.Out] column of an earlier
            kernel in the stage.
        dtype: The one dtype the kernel takes, checked per batch (a `TypeError` on a mismatch);
            prebuilt variants need not list it. `None` uses the column's dtype.
    """

    column: str
    dtype: DType | None = None

    def __init__(self, column: str, dtype: DTypeArg | None = None) -> None:
        object.__setattr__(self, "column", column)
        object.__setattr__(
            self,
            "dtype",
            None if dtype is None else dtype_of(dtype, f"forebay.kernel.In({column!r}, dtype=)"),
        )


@dataclass(frozen=True, init=False)
class Out:
    """A custom kernel's output column: allocated on the executor's stream, passed as a pointer.

    ```python
    forebay.kernel.Out("bright", forebay.DType.FLOAT32, forebay.kernel.like("image"))
    forebay.kernel.Out("sums", "float32", (forebay.kernel.samples(), 4), zero=True)
    ```

    Args:
        column: The batch column the output is delivered as.
        dtype: A [`forebay.DType`][forebay.DType], a library dtype, or
            [`forebay.kernel.dtype_like(column)`][forebay.kernel.dtype_like] for an input column's
            dtype.
        shape: The dimensions, each an integer, an expression, or
            [`forebay.kernel.dims`][forebay.kernel.dims] to splice in an input column's dimensions.
        zero: Fill the buffer with zeros before the launches. Otherwise it is not initialised.
        keep: Deliver the output. With `False`, the buffer is scratch space for the stage's later
            launches and is not delivered.
    """

    column: str
    dtype: DType | DTypeLike
    shape: tuple[ExprLike | Dims, ...]
    zero: bool = False
    keep: bool = True

    def __init__(
        self,
        column: str,
        dtype: DTypeArg | DTypeLike,
        shape: tuple[ExprLike | Dims, ...],
        zero: bool = False,
        keep: bool = True,
    ) -> None:
        object.__setattr__(self, "column", column)
        object.__setattr__(
            self,
            "dtype",
            dtype
            if isinstance(dtype, DTypeLike)
            else dtype_of(dtype, f"forebay.kernel.Out({column!r}, dtype=)"),
        )
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "zero", zero)
        object.__setattr__(self, "keep", keep)


@dataclass(frozen=True)
class Name:
    """A kernel's registered name per variant: `base`, then each `by` column's short dtype name.

    `forebay.kernel.Name("augment_post", "out_ptr")` names `augment_post_u8`, `augment_post_f32`,
    ... by the dtype of `out_ptr`.

    Args:
        base: The name's prefix.
        *by: The columns whose short dtype names (`u8`, `f32`, `bf16`, ...) are appended.
    """

    base: str
    by: tuple[str, ...] = ()

    def __init__(self, base: str, *by: str):
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "by", tuple(by))

    def __repr__(self) -> str:
        return f"forebay.kernel.Name({', '.join(map(repr, (self.base, *self.by)))})"

    def of(self, dtypes: Mapping[str, str]) -> str:
        """The name for these column dtypes.

        Args:
            dtypes: `{column: dtype name}` for every column in `by`.

        Returns:
            `base` and the short dtype names joined by `_`.
        """
        return "_".join([self.base, *(_SHORT[dtypes[c]] for c in self.by)])


class _Special:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"forebay.kernel.{self.name}"


SEED, DRAWS = _Special("SEED"), _Special("DRAWS")
"""`SEED`: the plan seed (`int64`). `DRAWS`: the samples' draw keys (`int64` pointer, one per
sample): the plan seed and the sample's use folded into one key (`batch["draw"]`), as
`forebay.random` describes."""


#: What a kernel argument can be bound to.
Binding: TypeAlias = (
    In | Out | NDArray | _Special | i64 | Expr | int | float | np.integer[Any] | np.floating[Any]
)


@dataclass(frozen=True, eq=False, init=False)
class Kernel:
    """Declare a Triton kernel: its function, parameter bindings and how many programs to launch.

    Pass it to [`Pipeline.kernel`][forebay.Pipeline.kernel], or try it on arrays with
    [`run`][forebay.kernel.run]. The top of this page has an example and the list of bindings.

    Args:
        fn: The `@triton.jit` function, or `"module:name"`.
        args: The binding of each parameter that is not a `tl.constexpr`.
        grid: The number of programs along each axis: one to three integers or expressions.
        constexprs: The value of each `tl.constexpr` parameter.
        num_warps: Triton's `num_warps`.
        name: A name for the kernel. `None` derives one from the function and the declaration.
        variants: The data types of the input columns to compile ahead of time, as `{column: dtype}`
            dicts. Otherwise the kernel is compiled when the first batch arrives.

    Raises:
        TypeError: `name` has the wrong type, or contains `{`."""

    #: A @triton.jit function or "module:name".
    fn: object
    args: dict[str, Binding]
    grid: tuple[ExprLike, ...]
    constexprs: Mapping[str, object]
    num_warps: int
    name: str | Name | None
    variants: tuple[dict[str, DType], ...]

    def __init__(
        self,
        fn: object,
        args: dict[str, Binding],
        grid: tuple[ExprLike, ...],
        constexprs: Mapping[str, object] | None = None,
        num_warps: int = 4,
        name: str | Name | None = None,
        variants: Iterable[Mapping[str, DTypeArg]] = (),
    ) -> None:
        if isinstance(name, str) and "{" in name:
            raise TypeError(
                f"Kernel(name={name!r}): placeholders are not accepted, "
                "pass forebay.kernel.Name(base, *columns)"
            )
        if name is not None and not isinstance(name, (str, Name)):
            raise TypeError(f"Kernel(name=): a str or forebay.kernel.Name (got {name!r})")
        object.__setattr__(self, "fn", fn)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "constexprs", {} if constexprs is None else constexprs)
        object.__setattr__(self, "num_warps", num_warps)
        object.__setattr__(self, "name", name)
        object.__setattr__(
            self,
            "variants",
            tuple(
                {c: dtype_of(d, f"Kernel(variants=[{{{c!r}: ...}}])") for c, d in v.items()}
                for v in variants
            ),
        )

    def variant_dtypes(self) -> list[dict[str, str]]:
        """`variants` as `{column: dtype name}` dicts (`[{}]` when there are none)."""
        return [{c: d.value for c, d in v.items()} for v in self.variants] or [{}]

    def function(self) -> object:
        """The kernel function (imported for a `"module:name"` kernel)."""
        if isinstance(self.fn, str):
            import importlib

            mod, name = self.fn.split(":")
            return getattr(importlib.import_module(mod), name)
        return self.fn

    def source_sha256(self) -> str:
        """The sha256 of the kernel's source.

        For a built-in (`"module:name"`) the module file's, else the function's source.
        """
        if isinstance(self.fn, str):
            import importlib.util

            spec = importlib.util.find_spec(self.fn.split(":")[0])
            assert spec is not None and spec.origin is not None
            return hashlib.sha256(pathlib.Path(spec.origin).read_bytes()).hexdigest()
        return hashlib.sha256(getattr(self.fn, "src", repr(self.fn)).encode()).hexdigest()

    def registered(self) -> Name:
        """The registered name.

        For user kernels: the function name, the declaration hash and each input column's dtype.
        """
        if isinstance(self.name, Name):
            return self.name
        if self.name is not None:
            return Name(self.name)
        cols = [b.column for b in self.args.values() if isinstance(b, In)]
        return Name(f"user_{self.fn_name()}_{self.declaration_sha256()[:16]}", *dict.fromkeys(cols))

    def declaration_sha256(self) -> str:
        """The sha256 of everything but the input dtypes that decides the binary.

        That is the source, each argument's binding type (output dtypes included), the constexprs
        and `num_warps`: two declarations of one function never share a registered name.
        """

        def tag(b: Binding) -> str:
            if isinstance(b, Out):
                return f"out:{_wire(b.dtype)}"
            if isinstance(b, np.ndarray):
                return f"table:{_dtype_name(b)}"
            if isinstance(b, (In, i64)) or b is SEED or b is DRAWS:
                return type(b).__name__ if not isinstance(b, _Special) else b.name
            return (
                "f32" if isinstance(b, (float, np.floating)) and not isinstance(b, bool) else "i32"
            )

        d = [
            self.source_sha256(),
            [(p, tag(b)) for p, b in self.args.items()],
            sorted((k, repr(v)) for k, v in self.constexprs.items()),
            self.num_warps,
        ]
        return hashlib.sha256(json.dumps(d).encode()).hexdigest()

    def variant(self, dtypes: Mapping[str, str]) -> str:
        """The registered name for these column dtypes.

        Args:
            dtypes: `{column: dtype name}`.
        """
        return self.registered().of(dtypes)

    def signature(self, dtypes: Mapping[str, str]) -> dict[str, str]:
        """The Triton signature for these column dtypes.

        Args:
            dtypes: `{column: dtype name}` (outputs' included).

        Returns:
            `{parameter: Triton type}`: the args in declaration order, then the constexprs.

        Raises:
            TypeError: An argument has an unsupported binding.
        """
        sig: dict[str, str] = {}
        for p, b in self.args.items():
            if isinstance(b, In):
                sig[p] = "*" + _TT[b.dtype.value if b.dtype is not None else dtypes[b.column]]
            elif isinstance(b, Out):
                sig[p] = "*" + _TT[_out_dtype(b, dtypes)]
            elif isinstance(b, np.ndarray):
                sig[p] = "*" + _TT[_dtype_name(b)]
            elif b is SEED:
                sig[p] = "i64"
            elif b is DRAWS:
                sig[p] = "*i64"
            elif isinstance(b, i64):
                sig[p] = "i64"
            elif isinstance(b, bool):
                sig[p] = "i32"
            elif isinstance(b, (float, np.floating)):
                sig[p] = "fp32"
            elif isinstance(b, (int, np.integer, Expr)):
                sig[p] = "i32"
            else:
                raise TypeError(
                    f"kernel {self.registered()!r}: argument {p}: unsupported binding {b!r}"
                )
        for p in self.constexprs:
            sig[p] = "constexpr"
        return sig

    def fn_name(self) -> str:
        """The kernel function's name."""
        return (
            self.fn.split(":")[1]
            if isinstance(self.fn, str)
            else str(getattr(self.fn, "__name__", "kernel"))
        )

    def compile(
        self,
        dtypes: Mapping[str, str],
        arch: int,
        bundle_dir: str | None = None,
        ptx_only: bool = False,
    ) -> Compiled:
        """Compile (or load) the variant for these column dtypes.

        The variant comes from the kernel cache, else it is compiled by Triton
        (`forebay.kernels.aot.compile_fn`).

        Args:
            dtypes: `{column: dtype name}`.
            arch: The GPU architecture, 10 x compute capability (`86` for 8.6).
            bundle_dir: A bundle directory to write the variant into.
            ptx_only: Produce PTX only, no cubin.

        Returns:
            The compiled kernel: launch metadata plus the `"cubin"`, `"ptx"` and `"source"` entries.

        Raises:
            ValueError: The args do not bind every parameter of the function by name.
        """
        from forebay.kernels.aot import compile_fn

        sig = self.signature(dtypes)
        if not isinstance(self.fn, str):
            order = getattr(self.fn, "arg_names", None)
            if order is not None:
                missing = [p for p in order if p not in sig]
                extra = [p for p in sig if p not in order]
                if missing or extra:
                    raise ValueError(
                        f"kernel {self.fn_name()}: bind every parameter by name "
                        f"(missing {missing}, unknown {extra})"
                    )
        return compile_fn(
            self.function,
            self.fn_name(),
            sig,
            dict(self.constexprs),
            self.num_warps,
            int(arch),
            self.source_sha256(),
            self.variant(dtypes),
            bundle_dir,
            ptx_only,
        )


def _out_dtype(o: Out, dtypes: Mapping[str, str]) -> str:
    """An output's dtype name (dtype_like resolved to that column's)."""
    if isinstance(o.dtype, DTypeLike):
        return dtypes[o.dtype.column]
    return o.dtype.value


def _dtype_name(x: Array) -> str:
    from forebay._arrays import dtype_name

    return dtype_name(getattr(x, "dtype", None))


# The stage: one KernelSpec over the batch's columns.

_REGISTERED: set[tuple[str, int]] = set()


class KernelStage:
    """The pipeline map stage behind [`Pipeline.kernel`][forebay.Pipeline.kernel].

    Runs the kernels' launches in order and puts their outputs into the batch. Usable on its own:
    `KernelStage(kernels)(batch)` takes and returns a batch dict.

    Args:
        kernels: The kernels to launch, in order. Each output column may be declared once.
        seed: The plan seed, bound to `forebay.kernel.SEED`.

    Raises:
        ValueError: An output column is declared twice, or a shape / number reads an output of the
            stage.
    """

    #: Runs on a CUDA device only (a CPU pipeline raises at iteration; see `Pipeline.to_numpy`).
    cuda_only = True

    def __init__(self, kernels: Iterable[Kernel], seed: int = 0) -> None:
        self.kernels = tuple(kernels)
        self.seed = int(seed)
        self.outputs: list[Out] = []
        self._out_index: dict[str, int] = {}
        for k in self.kernels:
            for b in k.args.values():
                if isinstance(b, Out):
                    if b.column in self._out_index:
                        raise ValueError(f"kernel stage: output {b.column!r} declared twice")
                    self._out_index[b.column] = len(self.outputs)
                    self.outputs.append(b)
        # Columns and constant tables, in first-use order.
        # ("column", name) or ("table", array).
        self.inputs: list[tuple[str, str | NDArray]] = []
        self._col_index: dict[str, int] = {}
        for k in self.kernels:
            for b in [*k.args.values(), *k.grid]:
                for c in self._columns_of(b):
                    self._column(c)
                if isinstance(b, np.ndarray):
                    self.inputs.append(("table", np.ascontiguousarray(b)))
        for o in self.outputs:
            for s in o.shape:
                for c in self._columns_of(s):
                    self._column(c)
        self._specs: dict[tuple[tuple[str, str], ...], F.KernelSpec] = {}
        # (input dtypes, device) -> executor.
        self._ready: dict[tuple[tuple[str, ...], int], F.KernelExec] = {}
        self._kept = [o for o in self.outputs if o.keep]

    def writes(self) -> tuple[str, ...]:
        """The keys the stage adds to the batch: its delivered outputs."""
        return tuple(o.column for o in self._kept)

    def _columns_of(self, b: object) -> list[str]:
        if isinstance(b, In):
            return [] if b.column in self._out_index else [b.column]
        if isinstance(b, i64):
            b = b.expr
        if isinstance(b, Expr):
            return sorted(b.columns())
        if isinstance(b, Dims):
            return [b.column]
        return []

    def _column(self, c: str) -> None:
        if c in self._out_index:
            raise ValueError(
                f"kernel stage: {c!r} is an output of the stage; "
                "shapes and numbers read inputs only"
            )
        if c not in self._col_index:
            self._col_index[c] = len(self.inputs)
            self.inputs.append(("column", c))

    def _lower(self, e: object) -> list[F.ExprOp]:
        from forebay import _forebay as F

        e = _expr(e)
        return [
            F.ExprOp(
                kind=getattr(F.ExprKind, kind),
                input=0 if c is None else self._col_index[c],
                axis=int(axis),
                value=int(value),
            )
            for kind, c, axis, value in e.ops
        ]

    def _shape_item(self, s: ExprLike | Dims) -> F.ShapeItem:
        from forebay import _forebay as F

        if isinstance(s, Dims):
            # (Rust: [start, stop), negatives from the end, stop 0 after a negative start and a
            # stop past the rank both mean "to the end")
            stop = (0 if s.start < 0 else _TO_END) if s.stop is None else int(s.stop)
            return F.ShapeItem(expr=[], splat=(self._col_index[s.column], int(s.start), stop))
        return F.ShapeItem(expr=self._lower(s), splat=None)

    def _spec(self, dtypes: Mapping[str, str]) -> F.KernelSpec:
        """The KernelSpec for this batch's column dtypes (variant names resolved)."""
        from forebay import _forebay as F

        key = tuple(sorted(dtypes.items()))
        if key in self._specs:
            return self._specs[key]
        tables = iter(i for i, (kind, _) in enumerate(self.inputs) if kind == "table")
        launches = []
        for k in self.kernels:
            args = []
            for p, b in k.args.items():
                if isinstance(b, In):
                    if b.column in self._out_index:
                        args.append(
                            F.Binding(
                                kind=F.BindKind.Output,
                                index=self._out_index[b.column],
                                expr=[],
                                value=0.0,
                            )
                        )
                    else:
                        args.append(
                            F.Binding(
                                kind=F.BindKind.Input,
                                index=self._col_index[b.column],
                                expr=[],
                                value=0.0,
                            )
                        )
                elif isinstance(b, Out):
                    args.append(
                        F.Binding(
                            kind=F.BindKind.Output,
                            index=self._out_index[b.column],
                            expr=[],
                            value=0.0,
                        )
                    )
                elif isinstance(b, np.ndarray):
                    args.append(
                        F.Binding(kind=F.BindKind.Input, index=next(tables), expr=[], value=0.0)
                    )
                elif b is SEED:
                    args.append(F.Binding(kind=F.BindKind.Seed, index=0, expr=[], value=0.0))
                elif b is DRAWS:
                    args.append(F.Binding(kind=F.BindKind.Positions, index=0, expr=[], value=0.0))
                elif isinstance(b, i64):
                    args.append(
                        F.Binding(
                            kind=F.BindKind.Int64, index=0, expr=self._lower(b.expr), value=0.0
                        )
                    )
                elif isinstance(b, (float, np.floating)) and not isinstance(b, bool):
                    args.append(
                        F.Binding(kind=F.BindKind.Float32, index=0, expr=[], value=float(b))
                    )
                else:
                    args.append(
                        F.Binding(
                            kind=F.BindKind.Int32,
                            index=0,
                            expr=self._lower(int(b) if isinstance(b, bool) else b),
                            value=0.0,
                        )
                    )
            launches.append(
                F.Launch(kernel=k.variant(dtypes), args=args, grid=[self._lower(g) for g in k.grid])
            )
        outs = [
            F.OutputSpec(
                dtype=_out_dtype(o, dtypes),
                shape=[self._shape_item(s) for s in o.shape],
                zero=bool(o.zero),
                returned=bool(o.keep),
            )
            for o in self.outputs
        ]
        spec = F.KernelSpec(outputs=outs, launches=launches)
        self._specs[key] = spec
        return spec

    def _ensure(self, dtypes: Mapping[str, str], device: int) -> None:
        """Compile and register every launch's variant for this GPU.

        Built-ins go through `forebay.kernels.ensure_compiled`; they fall back to the wheel's
        prebuilt PTX.
        """
        from forebay import _forebay
        from forebay.kernels import ensure_compiled

        ensure_compiled(device)
        arch = _arch(device)
        for k in self.kernels:
            if k.name is not None:
                continue
            name = k.variant(dtypes)
            # Compiled and registered once, by whichever thread is first.
            with locked():
                if (name, arch) in _REGISTERED:
                    continue
                c = k.compile(dtypes, arch)
                _forebay.register_triton_kernel(
                    name,
                    c["cubin"],
                    json.dumps({x: v for x, v in c.items() if x not in ("cubin", "ptx", "source")}),
                )
                _REGISTERED.add((name, arch))

    def __call__(self, batch: Batch) -> Batch:
        """Launch the kernels on the batch's arrays.

        Args:
            batch: The batch dict; its GPU arrays are the inputs.

        Returns:
            A copy of the batch with the `keep=True` outputs added, as arrays of the inputs'
            library.

        Raises:
            ValueError: The batch lacks a column that the kernels read, or holds no GPU array to run
                on.
        """
        from forebay._arrays import cuda_device, wrap_like

        self._need(batch)
        xs: list[Array] = []
        dev: int | None = None
        like_: Array = None
        for kind, v in self.inputs:
            x = batch[v] if isinstance(v, str) else v
            d = cuda_device(x) if hasattr(x, "__dlpack__") else None
            if d is not None:
                dev = d if dev is None else dev
                like_ = x if like_ is None else like_
            elif not isinstance(x, np.ndarray):
                x = np.ascontiguousarray(np.asarray(x))
            xs.append(x)
        # No bound input on a GPU: the batch's GPU columns decide.
        if dev is None:
            like_ = next((v for v in batch.values() if cuda_device(v) is not None), None)
            dev = None if like_ is None else cuda_device(like_)
        if dev is None:
            raise ValueError("kernel stage: no GPU array in the batch to run on")
        names = tuple(_dtype_name(x) for (kind, _), x in zip(self.inputs, xs) if kind == "column")
        ex = self._ready.get((names, dev))
        if ex is None:
            ex = self._ready[(names, dev)] = self._prepare(names, dev)
        pos = np.asarray(batch_draws(batch) if "draw" in batch else np.zeros(0), np.int64).reshape(
            -1
        )
        outs = ex.run(xs, pos)
        out = dict(batch)
        for o, t in zip(self._kept, outs):
            out[o.column] = wrap_like(t, like_)
        return out

    def _native(
        self,
        dtypes: dict[str, str],
        columns: Mapping[str, tuple[int | None, str | None]],
        device: int,
        name: str = "KernelStage",
    ) -> F.DeliveryStage:
        """The stage for the image engine's delivery thread.

        `dtypes` are the batch's columns there, to which the delivered outputs are added. `columns`
        says where each is (`_forebay.DeliveryStage`), and `name` is the stage's in reports."""
        from forebay import _forebay

        self._need(dtypes)
        names = tuple(dtypes[v] for _, v in self.inputs if isinstance(v, str))
        ex = self._prepare(names, device)
        inputs: list[tuple[int | None, str | None] | tuple[bytes, str, list[int]]] = [
            columns[v] if isinstance(v, str) else (v.tobytes(), v.dtype.name, list(v.shape))
            for _, v in self.inputs
        ]
        for o in self.outputs:
            dtypes[o.column] = _out_dtype(o, dtypes)
        outs = [columns.get(o.column, (None, o.column)) for o in self._kept]
        for o in self.outputs:
            if not o.keep:
                del dtypes[o.column]
        return _forebay.DeliveryStage.kernels(ex, inputs, outs, name)

    def _need(self, columns: Iterable[str]) -> None:
        """Check that `columns`, the batch's, hold every column that the kernels read."""
        have = list(columns)
        for _, v in self.inputs:
            if isinstance(v, str) and v not in have:
                raise ValueError(
                    f"kernel {', '.join(k.fn_name() for k in self.kernels)}: the batch has no "
                    f"column {v!r} to read (it has {', '.join(map(repr, have))})"
                )

    def _prepare(self, names: tuple[str, ...], dev: int) -> F.KernelExec:
        """The executor for these input dtypes on `dev` (checked, compiled, registered: once)."""
        from forebay import _forebay

        cols = [v for kind, v in self.inputs if isinstance(v, str)]
        dtypes = dict(zip(cols, names))
        for o in self.outputs:
            dtypes[o.column] = _out_dtype(o, dtypes)
        for k in self.kernels:
            for b in k.args.values():
                if (
                    isinstance(b, In)
                    and b.dtype is not None
                    and dtypes.get(b.column) != b.dtype.value
                ):
                    raise TypeError(
                        f"kernel {k.fn_name()}: column {b.column!r} must be {b.dtype!r}, got "
                        f"{dtypes.get(b.column)}"
                    )
        # (inputs whose dtype only names a variant must exist in the Rust DType set)
        for c, d in dtypes.items():
            if d not in _TT:
                raise TypeError(
                    f"kernel stage: column {c!r} has dtype {d}, not one forebay kernels take"
                )
        self._ensure(dtypes, dev)
        return _forebay.KernelExec(self._spec(dtypes), self.seed & 0xFFFFFFFFFFFFFFFF, device=dev)


#: A splat stop past any rank ("to the end": Rust clamps it to the rank).
_TO_END = 1 << 30


def _arch(device: int) -> int:
    from forebay import _forebay

    major, minor = _forebay.cuda_compute_capability(int(device))
    return 10 * major + minor


def run(
    kernels: Kernel | Iterable[Kernel],
    arrays: Mapping[str, Array],
    seed: int = 0,
    draws: npt.ArrayLike | None = None,
) -> dict[str, Array]:
    """Run kernels on arrays outside a pipeline.

    Args:
        kernels: One kernel or several, run in order.
        arrays: The input columns, `{column: array}` (DLPack arrays on the GPU).
        seed: The plan seed, bound to `forebay.kernel.SEED`.
        draws: The samples' draw keys, bound to `forebay.kernel.DRAWS` (in a pipeline,
            `batch["draw"]`). `None` binds no keys.

    Returns:
        `{output column: array}` of the `keep=True` outputs, as arrays of the inputs' library.

    Raises:
        ValueError: No input array is on a GPU.
    """
    k = (kernels,) if isinstance(kernels, Kernel) else tuple(kernels)
    st = KernelStage(k, seed)
    b = dict(arrays)
    if draws is not None:
        b["draw"] = np.asarray(draws, np.int64)
    out = st(b)
    return {o.column: out[o.column] for o in st.outputs if o.keep}
