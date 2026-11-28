"""Your own Triton kernels as pipeline stages, launched from Rust (Pipeline.kernel).

    @triton.jit
    def brighten(x, out, n, gain, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        tl.store(out + i, tl.load(x + i, mask=m) * gain, mask=m)

    k = fb.Kernel(brighten,
                  args={"x": fb.In("image"),                                   # a batch column
                        "out": fb.Out("bright", fb.DType.FLOAT32, fb.kernel.like("image")),
                        "n": fb.kernel.numel("image"),                         # int32 per batch
                        "gain": 1.5},                                          # float32 constant
                  grid=(fb.kernel.cdiv(fb.kernel.numel("image"), 1024),),
                  constexprs={"BLOCK": 1024})
    pipe = pipe.augment(...).kernel(k)                                         # batch["bright"]

The declaration is data (forebay_plan::kernel::KernelSpec): which columns a kernel reads, the
outputs to allocate (dtype, shape), its numbers (constants or expressions over the inputs' shapes
and the batch size) and its grid. forebay compiles each dtype variant for this GPU once (Triton;
cached on disk, forebay.kernels.cache), registers the cubin with Rust's launcher and runs the
launches from Rust per batch: inputs imported over DLPack (any library; host arrays uploaded),
outputs allocated on the executor's stream, inputs released once the GPU read them, the GIL
released throughout. For clusters without a compiler: declare `variants`, build a kernel directory
offline with forebay.kernels.bundle, ship it, and use forebay.kernels.cache(dir, compile=False):
kernels then only load from it, and a missing one raises KernelNotCached. Several kernels in one stage run in order and may read earlier outputs
(fb.In of an fb.Out column; keep=False outputs are scratch). fb.kernel.SEED and POSITIONS give the
plan seed and the samples' positions: with forebay.kernels.rand.uniform(seed, position, op, k) a
kernel's randomness is keyed exactly like the built-in ops' (deterministic, resumable).

Arguments are bound by name and must cover the kernel's non-constexpr parameters: fb.In(column),
fb.Out(...), a NumPy array (a constant table, uploaded), an int / fb.kernel expression (int32;
fb.kernel.i64(...) for int64), a float (float32), SEED (int64), POSITIONS (int64 pointer). Shapes,
numbers and grids must follow from the inputs' shapes: per-batch Python logic belongs in .map.
Built-in forebay ops are declared the same way (forebay.heatmap) and prebuilt into the wheel.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np

from forebay.options import DType, dtype_of

#: Rust DType names -> Triton pointer element types / the short names kernel variants use.
_TT = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16", "float64": "fp64", "uint8": "u8", "bool": "u8",
       "int16": "i16", "uint16": "u16", "int32": "i32", "int64": "i64"}
_SHORT = {"float32": "f32", "float16": "f16", "bfloat16": "bf16", "float64": "f64", "uint8": "u8", "bool": "u8",
          "int16": "i16", "uint16": "u16", "int32": "i32", "int64": "i64"}


# ---------------------------------------------------------------------------------------------
# Expressions over the inputs' shapes (evaluated in Rust per batch).

class Expr:
    """An integer expression over the inputs' shapes: dim / numel / samples, ints, + - * //,
    cdiv, minimum, maximum. Postfix steps (kind, column, axis, value)."""
    __slots__ = ("ops",)

    def __init__(self, ops):
        self.ops = tuple(ops)

    def _bin(self, other, kind, rev=False):
        a, b = (_expr(other), self) if rev else (self, _expr(other))
        return Expr(a.ops + b.ops + ((kind, None, 0, 0),))

    def __add__(self, o):
        return self._bin(o, "Add")

    def __radd__(self, o):
        return self._bin(o, "Add", True)

    def __sub__(self, o):
        return self._bin(o, "Sub")

    def __rsub__(self, o):
        return self._bin(o, "Sub", True)

    def __mul__(self, o):
        return self._bin(o, "Mul")

    def __rmul__(self, o):
        return self._bin(o, "Mul", True)

    def __floordiv__(self, o):
        return self._bin(o, "Div")

    def __rfloordiv__(self, o):
        return self._bin(o, "Div", True)

    def columns(self):
        return {c for _, c, _, _ in self.ops if c is not None}

    def __repr__(self):
        return f"Expr({list(self.ops)})"


def _expr(x) -> Expr:
    if isinstance(x, Expr):
        return x
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return Expr((("Const", None, 0, int(x)),))
    raise TypeError(f"kernel expression: an int or fb.kernel expression, got {x!r}")


def dim(column: str, axis: int) -> Expr:
    """Column `column`'s size along `axis` (negative: from the end)."""
    return Expr((("Dim", column, int(axis), 0),))


def numel(column: str) -> Expr:
    return Expr((("Numel", column, 0, 0),))


def samples() -> Expr:
    """The batch's sample count (its positions)."""
    return Expr((("Samples", None, 0, 0),))


def cdiv(a, b) -> Expr:
    return _expr(a)._bin(b, "Cdiv")


def minimum(a, b) -> Expr:
    return _expr(a)._bin(b, "Min")


def maximum(a, b) -> Expr:
    return _expr(a)._bin(b, "Max")


@dataclass(frozen=True)
class i64:
    """An expression passed as int64 (default: int32, checked to fit)."""
    expr: object


@dataclass(frozen=True)
class Dims:
    """In an output shape: column `column`'s dims [start, stop) (stop None: to the end)."""
    column: str
    start: int = 0
    stop: int | None = None


def dims(column: str, start: int = 0, stop: int | None = None) -> Dims:
    return Dims(column, start, stop)


def like(column: str) -> tuple:
    """An output shape: column `column`'s."""
    return (Dims(column),)


@dataclass(frozen=True)
class DTypeLike:
    """An output dtype: column `column`'s (fb.kernel.dtype_like)."""
    column: str


def dtype_like(column: str) -> DTypeLike:
    """An output dtype: input column `column`'s (the variant's)."""
    return DTypeLike(column)


def _wire(d) -> str:
    """A DType / DTypeLike as the declaration's dtype name ("{column}" for dtype_like)."""
    return "{" + d.column + "}" if isinstance(d, DTypeLike) else d.value


# ---------------------------------------------------------------------------------------------
# Bindings and the declaration.

@dataclass(frozen=True)
class In:
    """A batch column (or an earlier launch's output) as the kernel's pointer argument; `dtype`:
    the one dtype it takes (checked per batch; prebuilt variants need not list it), else the
    column's dtype picks the variant."""
    column: str
    dtype: DType | None = None

    def __post_init__(self):
        if self.dtype is not None:
            object.__setattr__(self, "dtype", dtype_of(self.dtype, f"fb.In({self.column!r}, dtype=)"))


@dataclass(frozen=True)
class Out:
    """An output column to allocate: dtype (fb.DType, a library dtype, or fb.kernel.dtype_like(column): that
    input column's), shape (ints, expressions, fb.kernel.dims), zeroed first or not; keep=False: scratch for
    later launches of the stage, not delivered."""
    column: str
    dtype: "DType | DTypeLike"
    shape: tuple
    zero: bool = False
    keep: bool = True

    def __post_init__(self):
        if not isinstance(self.dtype, DTypeLike):
            object.__setattr__(self, "dtype", dtype_of(self.dtype, f"fb.Out({self.column!r}, dtype=)"))


@dataclass(frozen=True)
class Name:
    """A kernel's registered name per variant: `base`, then the short dtype name of each column in `by`
    (fb.kernel.Name("augment_post", "out_ptr") -> augment_post_u8, augment_post_f32, ...)."""
    base: str
    by: tuple = ()

    def __init__(self, base: str, *by: str):
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "by", tuple(by))

    def __repr__(self):
        return f"fb.kernel.Name({', '.join(map(repr, (self.base, *self.by)))})"

    def of(self, dtypes: dict) -> str:
        """The name for these column dtypes ({column: dtype name})."""
        return "_".join([self.base, *(_SHORT[dtypes[c]] for c in self.by)])


class _Special:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"fb.kernel.{self.name}"


#: The plan seed (int64) / the samples' positions (int64 pointer, one per sample).
SEED, POSITIONS = _Special("SEED"), _Special("POSITIONS")


@dataclass(frozen=True, eq=False)
class Kernel:
    """A Triton kernel launch: `fn` (@triton.jit, or "module:name"), `args` {parameter: binding}
    for its non-constexpr parameters, `grid` (1 to 3 ints / expressions; () for a kernel a Rust
    executor launches: the declaration then states its signature only), `constexprs`,
    `num_warps`. `name`: the registered name (built-ins): a str, or fb.kernel.Name(base, *columns) for a
    name per input dtype; `variants`: the dtypes {column: dtype} to prebuild (forebay.kernels.bundle)."""
    fn: object
    args: dict
    grid: tuple
    constexprs: dict = field(default_factory=dict)
    num_warps: int = 4
    name: "str | Name | None" = None
    variants: tuple = ()

    def __post_init__(self):
        if isinstance(self.name, str) and "{" in self.name:
            raise TypeError(f"Kernel(name={self.name!r}): placeholders are not accepted, pass fb.kernel.Name(base, *columns)")
        if self.name is not None and not isinstance(self.name, (str, Name)):
            raise TypeError(f"Kernel(name=): a str or fb.kernel.Name (got {self.name!r})")
        object.__setattr__(self, "variants", tuple(
            {c: dtype_of(d, f"Kernel(variants=[{{{c!r}: ...}}])") for c, d in v.items()} for v in self.variants))

    def variant_dtypes(self) -> list:
        """`variants` as {column: dtype name} (compile / variant)."""
        return [{c: d.value for c, d in v.items()} for v in self.variants] or [{}]

    def function(self):
        if isinstance(self.fn, str):
            import importlib

            mod, name = self.fn.split(":")
            return getattr(importlib.import_module(mod), name)
        return self.fn

    def source_sha256(self) -> str:
        """sha256 of the kernel's source: its module file for built-ins ("module:name"), else the
        function's source."""
        if isinstance(self.fn, str):
            import importlib.util

            origin = importlib.util.find_spec(self.fn.split(":")[0]).origin
            return hashlib.sha256(open(origin, "rb").read()).hexdigest()
        return hashlib.sha256(getattr(self.fn, "src", repr(self.fn)).encode()).hexdigest()

    def registered(self) -> Name:
        """The registered name (user kernels: fn name, declaration hash and each input column's dtype)."""
        if isinstance(self.name, Name):
            return self.name
        if self.name is not None:
            return Name(self.name)
        cols = [b.column for b in self.args.values() if isinstance(b, In)]
        return Name(f"user_{self.fn_name()}_{self.declaration_sha256()[:16]}", *dict.fromkeys(cols))

    def declaration_sha256(self) -> str:
        """sha256 of everything but the input dtypes that decides the binary: the source, each
        argument's binding type (output dtypes included), the constexprs and num_warps (two
        declarations of one function never share a registered name)."""
        def tag(b):
            if isinstance(b, Out):
                return f"out:{_wire(b.dtype)}"
            if isinstance(b, np.ndarray):
                return f"table:{_dtype_name(b)}"
            if isinstance(b, (In, i64)) or b is SEED or b is POSITIONS:
                return type(b).__name__ if not isinstance(b, _Special) else b.name
            return "f32" if isinstance(b, (float, np.floating)) and not isinstance(b, bool) else "i32"
        d = [self.source_sha256(), [(p, tag(b)) for p, b in self.args.items()],
             sorted((k, repr(v)) for k, v in self.constexprs.items()), self.num_warps]
        return hashlib.sha256(json.dumps(d).encode()).hexdigest()

    def variant(self, dtypes: dict) -> str:
        """The registered name for these column dtypes."""
        return self.registered().of(dtypes)

    def signature(self, dtypes: dict) -> dict:
        """The Triton signature (args in declaration order, then the constexprs) for these column
        dtypes (outputs' included)."""
        sig = {}
        for p, b in self.args.items():
            if isinstance(b, In):
                sig[p] = "*" + _TT[b.dtype.value if b.dtype is not None else dtypes[b.column]]
            elif isinstance(b, Out):
                sig[p] = "*" + _TT[_out_dtype(b, dtypes)]
            elif isinstance(b, np.ndarray):
                sig[p] = "*" + _TT[_dtype_name(b)]
            elif b is SEED:
                sig[p] = "i64"
            elif b is POSITIONS:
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
                raise TypeError(f"kernel {self.registered()!r}: argument {p}: unsupported binding {b!r}")
        for p in self.constexprs:
            sig[p] = "constexpr"
        return sig

    def fn_name(self) -> str:
        return self.fn.split(":")[1] if isinstance(self.fn, str) else getattr(self.fn, "__name__", "kernel")

    def compile(self, dtypes: dict, arch: int, into: str | None = None, ptx_only: bool = False) -> dict:
        """The variant for these column dtypes on `arch` (10 x compute capability): from the kernel
        cache, else compiled by Triton (forebay.kernels.aot.compile_fn; into: a bundle dir)."""
        from forebay.kernels.aot import compile_fn

        sig = self.signature(dtypes)
        if not isinstance(self.fn, str):  # (check the bindings against the parameters)
            order = getattr(self.fn, "arg_names", None)
            if order is not None:
                missing = [p for p in order if p not in sig]
                extra = [p for p in sig if p not in order]
                if missing or extra:
                    raise ValueError(f"kernel {self.fn_name()}: bind every parameter by name "
                                     f"(missing {missing}, unknown {extra})")
        return compile_fn(self.function, self.fn_name(), sig, dict(self.constexprs), self.num_warps, int(arch),
                          self.source_sha256(), self.variant(dtypes), into, ptx_only)


def _out_dtype(o: Out, dtypes: dict) -> str:
    """An output's dtype name (dtype_like resolved to that column's)."""
    if isinstance(o.dtype, DTypeLike):
        return dtypes[o.dtype.column]
    return o.dtype.value


def _dtype_name(x) -> str:
    from forebay.arrays import dtype_name

    return dtype_name(getattr(x, "dtype", None))


# ---------------------------------------------------------------------------------------------
# The stage: one KernelSpec over the batch's columns.

_REGISTERED: set = set()


class KernelStage:
    """The pipeline map stage (Pipeline.kernel): the kernels' launches in order, outputs into the
    batch. Usable on its own: KernelStage(kernels)(batch dict)."""

    def __init__(self, kernels, seed: int = 0):
        self.kernels = tuple(kernels)
        self.seed = int(seed)
        self.outputs, self._out_index = [], {}
        for k in self.kernels:
            for b in k.args.values():
                if isinstance(b, Out):
                    if b.column in self._out_index:
                        raise ValueError(f"kernel stage: output {b.column!r} declared twice")
                    self._out_index[b.column] = len(self.outputs)
                    self.outputs.append(b)
        # Inputs: batch columns read or measured, and constant tables, in first-use order.
        self.inputs = []  # ("column", name) or ("table", array)
        self._col_index = {}
        for k in self.kernels:
            for b in list(k.args.values()) + list(k.grid):
                for c in self._columns_of(b):
                    self._column(c)
                if isinstance(b, np.ndarray):
                    self.inputs.append(("table", np.ascontiguousarray(b)))
        for o in self.outputs:
            for s in o.shape:
                for c in self._columns_of(s):
                    self._column(c)
        self._specs = {}
        self._ready = {}  # (input dtypes, device) -> executor
        self._kept = [o for o in self.outputs if o.keep]

    def _columns_of(self, b):
        if isinstance(b, In):
            return [] if b.column in self._out_index else [b.column]
        if isinstance(b, i64):
            b = b.expr
        if isinstance(b, Expr):
            return sorted(b.columns())
        if isinstance(b, Dims):
            return [b.column]
        return []

    def _column(self, c):
        if c in self._out_index:
            raise ValueError(f"kernel stage: {c!r} is an output of the stage; shapes and numbers read inputs only")
        if c not in self._col_index:
            self._col_index[c] = len(self.inputs)
            self.inputs.append(("column", c))

    def _lower(self, e):
        from forebay import _forebay as F

        e = _expr(e)
        return [F.ExprOp(kind=getattr(F.ExprKind, kind), input=0 if c is None else self._col_index[c], axis=int(axis),
                         value=int(value)) for kind, c, axis, value in e.ops]

    def _shape_item(self, s):
        from forebay import _forebay as F

        if isinstance(s, Dims):
            # (Rust: [start, stop), negatives from the end, stop 0 after a negative start and a
            # stop past the rank both mean "to the end")
            stop = (0 if s.start < 0 else _TO_END) if s.stop is None else int(s.stop)
            return F.ShapeItem(expr=[], splat=(self._col_index[s.column], int(s.start), stop))
        return F.ShapeItem(expr=self._lower(s), splat=None)

    def _spec(self, dtypes: dict):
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
                        args.append(F.Binding(kind=F.BindKind.Output, index=self._out_index[b.column], expr=[], value=0.0))
                    else:
                        args.append(F.Binding(kind=F.BindKind.Input, index=self._col_index[b.column], expr=[], value=0.0))
                elif isinstance(b, Out):
                    args.append(F.Binding(kind=F.BindKind.Output, index=self._out_index[b.column], expr=[], value=0.0))
                elif isinstance(b, np.ndarray):
                    args.append(F.Binding(kind=F.BindKind.Input, index=next(tables), expr=[], value=0.0))
                elif b is SEED:
                    args.append(F.Binding(kind=F.BindKind.Seed, index=0, expr=[], value=0.0))
                elif b is POSITIONS:
                    args.append(F.Binding(kind=F.BindKind.Positions, index=0, expr=[], value=0.0))
                elif isinstance(b, i64):
                    args.append(F.Binding(kind=F.BindKind.Int64, index=0, expr=self._lower(b.expr), value=0.0))
                elif isinstance(b, (float, np.floating)) and not isinstance(b, bool):
                    args.append(F.Binding(kind=F.BindKind.Float32, index=0, expr=[], value=float(b)))
                else:
                    args.append(F.Binding(kind=F.BindKind.Int32, index=0, expr=self._lower(int(b) if isinstance(b, bool) else b),
                                          value=0.0))
            launches.append(F.Launch(kernel=k.variant(dtypes), args=args, grid=[self._lower(g) for g in k.grid]))
        outs = [F.OutputSpec(dtype=_out_dtype(o, dtypes), shape=[self._shape_item(s) for s in o.shape], zero=bool(o.zero),
                             returned=bool(o.keep)) for o in self.outputs]
        spec = F.KernelSpec(outputs=outs, launches=launches)
        self._specs[key] = spec
        return spec

    def _ensure(self, dtypes: dict, device: int):
        """Every launch's variant compiled for this GPU and registered (built-ins: by
        forebay.kernels.ensure_compiled; they fall back to the wheel's prebuilt PTX)."""
        from forebay import _forebay
        from forebay.kernels import ensure_compiled

        ensure_compiled(device)
        arch = _arch(device)
        for k in self.kernels:
            if k.name is not None:
                continue
            name = k.variant(dtypes)
            if (name, arch) in _REGISTERED:
                continue
            c = k.compile(dtypes, arch)
            _forebay.register_triton_kernel(name, c["cubin"], json.dumps({x: v for x, v in c.items()
                                                                          if x not in ("cubin", "ptx", "source")}))
            _REGISTERED.add((name, arch))

    def __call__(self, batch):
        from forebay.arrays import cuda_device, wrap_like

        xs, dev, like_ = [], None, None
        for kind, v in self.inputs:
            x = batch[v] if kind == "column" else v
            d = cuda_device(x) if hasattr(x, "__dlpack__") else None
            if d is not None:
                dev = d if dev is None else dev
                like_ = x if like_ is None else like_
            elif not isinstance(x, np.ndarray):
                x = np.ascontiguousarray(np.asarray(x))
            xs.append(x)
        if dev is None:  # (no bound input on a GPU: the batch's GPU columns decide)
            like_ = next((v for v in batch.values() if cuda_device(v) is not None), None)
            dev = None if like_ is None else cuda_device(like_)
        if dev is None:
            raise ValueError("kernel stage: no GPU array in the batch to run on")
        names = tuple(_dtype_name(x) for (kind, _), x in zip(self.inputs, xs) if kind == "column")
        ex = self._ready.get((names, dev))
        if ex is None:
            ex = self._ready[(names, dev)] = self._prepare(names, dev)
        pos = np.asarray(batch.get("position", np.zeros(0)), np.int64).reshape(-1).tolist()
        outs = ex.run(xs, pos)
        out = dict(batch)
        for o, t in zip(self._kept, outs):
            out[o.column] = wrap_like(t, like_)
        return out

    def _prepare(self, names: tuple, dev: int):
        """The executor for these input dtypes on `dev` (checked, compiled, registered: once)."""
        from forebay import _forebay

        cols = [v for kind, v in self.inputs if kind == "column"]
        dtypes = dict(zip(cols, names))
        for o in self.outputs:
            dtypes[o.column] = _out_dtype(o, dtypes)
        for k in self.kernels:
            for b in k.args.values():
                if isinstance(b, In) and b.dtype is not None and dtypes.get(b.column) != b.dtype.value:
                    raise TypeError(f"kernel {k.fn_name()}: column {b.column!r} must be {b.dtype!r}, got "
                                    f"{dtypes.get(b.column)}")
        # (inputs whose dtype only names a variant must exist in the Rust DType set)
        for c, d in dtypes.items():
            if d not in _TT:
                raise TypeError(f"kernel stage: column {c!r} has dtype {d}, not one forebay kernels take")
        self._ensure(dtypes, dev)
        return _forebay.KernelExec(self._spec(dtypes), self.seed & 0xFFFFFFFFFFFFFFFF, device=dev)


#: A splat stop past any rank ("to the end": Rust clamps it to the rank).
_TO_END = 1 << 30


def _arch(device: int) -> int:
    from forebay import _forebay

    major, minor = _forebay.cuda_compute_capability(int(device))
    return 10 * major + minor


def run(kernels, arrays: dict, seed: int = 0, positions=None) -> dict:
    """The kernels on `arrays` ({column: array}) outside a pipeline: {output column: array}."""
    k = (kernels,) if isinstance(kernels, Kernel) else tuple(kernels)
    st = KernelStage(k, seed)
    b = dict(arrays)
    if positions is not None:
        b["position"] = np.asarray(positions, np.int64)
    out = st(b)
    return {o.column: out[o.column] for o in st.outputs if o.keep}
