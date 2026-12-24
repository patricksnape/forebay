"""Python(fn): per-sample Python code on forebay's plan and IO.

forebay plans every step (shuffle, weights / where / rules, window plans, ranks, resume and
plan_view all apply), reads each planned row's blob bytes ahead with its own IO (ranged, coalesced,
local or object storage; a window plan's step comes from its resident window), and calls
`fn(sample)` for every sample in a thread pool. Results are returned in plan order and collated
into a batch. Libraries that release the GIL (OpenCV, PIL decoding, numpy, torchvision io) scale
with `threads`.

A sample is a dict:
- "row", "position", "epoch", "copy": where the plan put it;
- "draw": the use's draw key (an int, the `batch["draw"]` an engine gives that use): the same for
  any thread count, rank layout or resume. Draw random numbers from it with
  `forebay.random.uniform(draw, op, k)` and `forebay.random.normal`;
- one key per read blob column: a zero-copy read-only view of forebay's read buffer
  (blobs=forebay.Blobs.VIEW, default: memoryview(x), np.frombuffer(x, np.uint8),
  cv2.imdecode(np.frombuffer(x, np.uint8), ..) read it in place; bytes(x) copies; keep bytes(x), not
  x, beyond the sample) or bytes (blobs=forebay.Blobs.BYTES); None if unreadable;
- the pipeline's `forebay.Fields` of the row;
- "read": read(rows, columns=None) -> [{column: bytes}] for extra rows (mosaics, pairs, negatives).
"""

from __future__ import annotations

import numbers
import queue
import itertools
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from forebay._typing import NDArray
from forebay._arrays import pinned_copy
from forebay.errors import StepFailed
from forebay.keys import _CAUSE, _LOST, _ZEROED, Meta, SampleKey
from forebay.options import Blobs, ViewKind, Last, OnError, OnFailure

if TYPE_CHECKING:
    import torch

    from forebay import Pipeline, _DeviceArg, _forebay, _Lane
    from forebay.plan_view import PlanView

#: What fn receives: the keys above (row, position, epoch, copy, draw, read, blobs, fields).
Sample: TypeAlias = dict[str, Any]
#: One planned use: (row, position, epoch, copy, draw key).
_Use: TypeAlias = tuple[int, int, int, int, int]
#: (step, uses, per use its blobs (None: unreadable), whether it is an empty batch's padding).
_Item: TypeAlias = tuple[int, list[_Use], list[list["_forebay.Blob | bytes | None"]], bool]
#: One sample of a step: (step, slot).
_Slot: TypeAlias = tuple[int, int]


def knobs(pipe: Pipeline) -> tuple[int, int, int]:
    """The Python engine's `(threads, lookahead, steps in flight)`: `Tuning.python`'s or 8, 4, 2."""
    t = pipe._tuning.python if pipe._tuning is not None else None
    return (
        (t.threads if t and t.threads else 8),
        (t.lookahead if t and t.lookahead else 4),
        (t.steps_in_flight if t and t.steps_in_flight else 2),
    )


def pinned_bytes(pipe: Pipeline) -> int | None:
    """A GPU decode engine's pinned staging bytes: `Tuning.python.pinned_mb`, else None (sized)."""
    t = pipe._tuning.python if pipe._tuning is not None else None
    return None if t is None or t.pinned_mb is None else int(t.pinned_mb * (1 << 20))


@dataclass(frozen=True)
class FieldsOf:
    """The function of a pipeline of `Fields` alone.

    The fields are the batch, gathered per step, with no blob read and no call per sample."""

    def __call__(self, sample: Sample) -> dict[str, Any]:
        """Return nothing of the sample: the stage adds the fields to the batch.

        Args:
            sample: The sample."""
        return {}


@dataclass(frozen=True)
class Worker:
    """One of the Python stage's worker threads, as `Python(worker_init=)` receives it.

    Attributes:
        id: The thread's number, from 0.
        count: How many worker threads the stage runs (`forebay.tuning.Python(threads=)`).
    """

    id: int
    count: int


@dataclass(frozen=True)
class _Python:
    #: fn(sample), or fn(sample, state) with worker_init.
    fn: Callable[..., Any]
    columns: tuple[str, ...] | None = None
    #: Collates a step's results (fn's returns, in plan order) into a batch (default_collate).
    collate: Callable[[list[Any]], Any] | None = None
    device: _DeviceArg | None = None
    on_error: OnError = OnError.RAISE
    blobs: Blobs = Blobs.VIEW
    #: Called once per worker thread before its first sample; its return is fn's second argument.
    worker_init: Callable[[Worker], Any] | None = None


def _odd_shape(items: Sequence[Any]) -> str:
    """Where `items` first differ in shape: "(3,) for sample 0, (2,) for sample 1"."""
    first = tuple(items[0].shape)
    for i, x in enumerate(items):
        if (shape := getattr(x, "shape", None)) is None:
            return f"an array for sample 0, {type(x).__name__} for sample {i}"
        if tuple(shape) != first:
            return f"{first} for sample 0, {tuple(shape)} for sample {i}"
    return ""


def _stacked(items: Sequence[Any], key: str, stack: Callable[[], Any]) -> Any:
    """`stack()`, or a ValueError that names the entry and the samples whose shapes differ."""
    if odd := _odd_shape(items):
        raise ValueError(
            f"Python: the function's results{key and ' under ' + key} have different shapes in one "
            f"batch: {odd} of the step. Return one shape (pad or crop), or pass "
            "Python(collate=) to batch them yourself"
        )
    return stack()


# Returns the collated structure of fn's returns.
def default_collate(items: Sequence[Any], pinned: bool = False, key: str = "") -> Any:
    """Collate the results of `fn` into a batch.

    Numpy arrays and torch tensors are stacked, numbers become a numpy array, dicts and tuples
    recurse per key or position, and anything else stays a list.

    Args:
        items: One result of `fn` per sample, in plan order.
        pinned: Stack arrays and CPU tensors into torch tensors in pinned host memory, which a GPU
            copies from directly (the stage on a GPU sets it; needs torch with CUDA).
        key: Where `items` are in the function's result, for error messages, such as `['points']`.

    Returns:
        The collated structure, shaped like one item.

    Raises:
        ValueError: The arrays of an entry differ in shape, or a result lacks a key of the first.
    """
    x = items[0]
    if isinstance(x, dict):
        for i, it in enumerate(items):
            if lost := [k for k in x if not isinstance(it, dict) or k not in it]:
                raise ValueError(
                    f"Python: the function's result for sample {i} of the step has no "
                    f"{key}[{lost[0]!r}], which sample 0's has: return the same keys for every "
                    "sample"
                )
        return {k: default_collate([it[k] for it in items], pinned, f"{key}[{k!r}]") for k in x}
    if isinstance(x, tuple):
        return tuple(
            default_collate(list(z), pinned, f"{key}[{i}]") for i, z in enumerate(zip(*items))
        )
    if isinstance(x, np.ndarray):
        dt = _torch_dtype(x.dtype) if pinned else None
        if dt is not None:
            import torch

            out = torch.empty((len(items), *x.shape), dtype=dt, pin_memory=True)
            _stacked(items, key, lambda: np.stack(items, out=out.numpy()))
            return out
        return _stacked(items, key, lambda: np.stack(items))
    if not isinstance(x, bool) and isinstance(x, numbers.Number):
        return np.asarray(items)
    try:
        import torch

        if isinstance(x, torch.Tensor):
            if pinned and x.device.type == "cpu":
                out = torch.empty((len(items), *x.shape), dtype=x.dtype, pin_memory=True)
                return _stacked(items, key, lambda: torch.stack(list(items), out=out))
            return _stacked(items, key, lambda: torch.stack(list(items)))
    except ImportError:
        pass
    return list(items)


def _torch_dtype(dtype: np.dtype[Any]) -> torch.dtype | None:
    """The torch dtype of a NumPy dtype (None: torch has none, such as objects and strings)."""
    import torch

    try:
        return torch.from_numpy(np.empty(0, dtype)).dtype
    except (TypeError, ValueError):
        return None


def _zero_of(obj: Any) -> Any:
    """Return a result shaped like `obj` with its arrays, tensors and numbers zero, and text empty.

    Dicts and tuples are zeroed item by item. Anything else becomes None."""
    if isinstance(obj, dict):
        return {k: _zero_of(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_zero_of(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return np.zeros_like(obj)
    if isinstance(obj, (numbers.Number, str, bytes, list)):
        return type(obj)()
    if hasattr(obj, "new_zeros"):
        # A torch tensor.
        return obj.new_zeros(obj.shape)
    return None


def _none_of(obj: Any) -> Any:
    """Cut a collated batch to no items: each array, tensor and list along its first dimension.

    Dicts and tuples are cut item by item."""
    if isinstance(obj, dict):
        return {k: _none_of(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_none_of(v) for v in obj)
    if isinstance(obj, list):
        return []
    if getattr(obj, "ndim", 0) >= 1:
        return obj[:0]
    return obj


def _to_device(obj: Any, dev: torch.device) -> Any:
    import torch

    if isinstance(obj, dict):
        return {k: _to_device(v, dev) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_device(v, dev) for v in obj)
    # A CPU destination: no pinned staging, which needs CUDA.
    cpu = dev.type == "cpu"
    if isinstance(obj, np.ndarray) and obj.dtype != object:
        t = torch.from_numpy(obj)
        return t if cpu else pinned_copy(t).to(dev, non_blocking=True)
    if isinstance(obj, torch.Tensor):
        if cpu or obj.device.type != "cpu":
            return obj.to(dev)
        return (obj if obj.is_pinned() else pinned_copy(obj)).to(dev, non_blocking=True)
    return obj


def row_source(pipe: Pipeline, read_blobs: bool = True) -> _forebay.RowSource:
    """Return the `RowSource` of a pipeline of rows.

    Args:
        pipe: A pipeline with a `forebay.Python` source, a window engine, or decoded and raw byte
            columns.
        read_blobs: False: it plans the rows and knows their sizes, and holds no read buffers or
            cache.
    """
    from forebay import _forebay

    p, spec = pipe.plan, pipe._python
    kw: dict[str, Any] = dict(
        seed=p.seed,
        dp_size=p.world_size,
        dp_rank=p.rank,
        shuffle=p.shuffle.value,
        io_limit=max(pipe._io_limit, 32),
        endpoint=p.dataset.endpoint,
        region=p.dataset.region,
    )
    kw.update(pipe._spec_kw())
    # Decoded and raw byte columns: their decode lanes' rows.
    if spec is None:
        cols = [d.decoder.column for d in pipe._decoders] + list(pipe._bytes)
        return _forebay.RowSource(
            p.dataset._root, p.local_batch_size, cols, read_blobs=read_blobs, **kw
        )
    return _forebay.RowSource(
        p.dataset._root,
        p.local_batch_size,
        None if spec.columns is None else list(spec.columns),
        read_blobs=read_blobs and not isinstance(spec.fn, FieldsOf),
        **kw,
    )


def iter_python(pipe: Pipeline, engines: list[_Lane]) -> Generator[tuple[int, Any], None, None]:
    """Run a python-stage pipeline: read each step's blobs, call `fn` per sample, collate.

    Args:
        pipe: A pipeline with a `forebay.Python` source.
        engines: Receives the row source, so the caller can close it.

    Yields:
        `(step, batch)` in plan order.
    """
    spec = pipe._python
    from forebay._decode import iter_decoded

    # Its decode engine reads and decodes.
    if spec is None:
        yield from iter_decoded(pipe, engines)
        return
    src = row_source(pipe)
    engines.append(src)
    if isinstance(spec.fn, FieldsOf):
        yield from _iter_fields(pipe, src)
        return
    fields = None
    if pipe._fields:
        from forebay import _resolve_fields

        # Typed as the built-in engines deliver them.
        fields = _resolve_fields(pipe)
    # (list fields are gathered natively after this stage: `Pipeline._per_step`)
    cols = src.columns
    copy = spec.blobs is Blobs.BYTES

    def read(
        rows: Iterable[int], columns: Sequence[str] | None = None
    ) -> list[dict[str, _forebay.Blob | bytes | None]]:
        got = src.read(
            [int(r) for r in rows], None if columns is None else list(columns), copy=copy
        )
        names = cols if columns is None else list(columns)
        return [dict(zip(names, r)) for r in got]

    timing = pipe._state.setdefault("python_stage", {"read_s": 0.0, "fn_s": 0.0, "collate_s": 0.0})
    # The reader and worker threads add to `timing` at once.
    timing_lock = threading.Lock()

    def add_time(name: str, t0: float) -> None:
        dt = time.perf_counter() - t0
        with timing_lock:
            timing[name] += dt

    stop = threading.Event()
    threads, lookahead, steps_in_flight = knobs(pipe)
    q: queue.Queue[_Item | BaseException] = queue.Queue(maxsize=max(1, lookahead))
    start = pipe._start_step or 0

    # Several steps read at once, handed on in step order, so IO never idles on one slow read.
    n_ahead = max(1, steps_in_flight)
    rpool = ThreadPoolExecutor(max_workers=n_ahead, thread_name_prefix="forebay-python-io")

    # (a Last.PARTIAL epoch's last step: only its real items reach the function and the collate)
    partial = pipe.plan._last is Last.PARTIAL
    planner = pipe._state.get("_planner") if partial else None
    if partial and planner is None:
        planner = pipe._state["_planner"] = pipe._planner()

    def read_step(s: int) -> _Item:
        uses = src.steps(s, 1)[0]
        empty = False
        if planner is not None:
            n = int(planner.valid(s))
            # (an empty rank still runs one padding use, for the batch's structure)
            empty = n == 0 and len(uses) > 0
            uses = uses[: max(n, 1 if empty else 0)]
        t = time.perf_counter()
        blobs = src.read([u[0] for u in uses], step=s, copy=copy)
        add_time("read_s", t)
        return s, uses, blobs, empty

    def reader() -> None:
        s = start
        ahead: deque[Future[_Item]] = deque()
        try:
            while not stop.is_set():
                while len(ahead) < n_ahead:
                    ahead.append(rpool.submit(read_step, s))
                    s += 1
                item = ahead.popleft().result()
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        pass
        except BaseException as e:
            # Surfaced to the consumer, unless it is gone.
            while not stop.is_set():
                try:
                    q.put(e, timeout=0.1)
                    break
                except queue.Full:
                    pass

    th = threading.Thread(target=reader, name="forebay-python-read", daemon=True)
    th.start()

    local = threading.local()
    workers = itertools.count()
    workers_lock = threading.Lock()

    def state() -> Any:
        # This thread's worker_init result, made on its first sample; a failing worker_init raises.
        if not hasattr(local, "state"):
            with workers_lock:
                n = next(workers)
            assert spec.worker_init is not None
            local.state = spec.worker_init(Worker(n, max(1, threads)))
        return local.state

    # The errors of replaced samples (on_error=REPLACE), until their step is made. Not the calls'
    # results: a pool thread's frame would hold its error, whose traceback holds that frame, and
    # the cycle would keep the sample's read buffer until the garbage collector runs.
    errors: dict[_Slot, Exception] = {}

    def call(sample: Sample, at: _Slot) -> Any:
        t = time.perf_counter()
        st = state() if spec.worker_init is not None else None
        try:
            return spec.fn(sample) if spec.worker_init is None else spec.fn(sample, st)
        except Exception as e:  # noqa: BLE001
            # User code can raise anything.
            if spec.on_error is OnError.RAISE:
                e.add_note(
                    f"forebay: raised by the Python function for row {sample[Meta.ROW.value]} "
                    "(Python(on_error=forebay.OnError.REPLACE) replaces such samples)"
                )
                raise
            errors[at] = e
            # A loop that has stopped collects no more. Checked after storing: the loop sets `stop`
            # and then clears `errors`, so one of the two drops this error.
            if stop.is_set():
                errors.pop(at, None)
            return None
        finally:
            add_time("fn_s", t)

    pool = ThreadPoolExecutor(max_workers=max(1, threads), thread_name_prefix="forebay-python")
    inflight: deque[tuple[int, list[_Use], list[Future[Any]], bool]] = deque()
    dev = None
    if spec.device is not None or pipe._library == "torch":
        import torch

        # (the pipeline's output device, so to_torch("cpu") delivers torch tensors too)
        dev = torch.device(
            spec.device
            if spec.device is not None
            else "cpu"
            if pipe._device is None
            else f"cuda:{pipe._device}"
        )
    # Each step's failures, beside the batch: any collate's output.
    fails_out = pipe._state.get("_fails")
    log = pipe._state["_failures"].named("python")

    def submit() -> None:
        item = q.get()
        if isinstance(item, BaseException):
            raise item
        s, uses, blobs, empty = item
        calls = []
        for i, ((row, position, epoch, copy, draw), b) in enumerate(zip(uses, blobs)):
            smp = {
                Meta.ROW.value: row,
                Meta.POSITION.value: position,
                Meta.EPOCH.value: epoch,
                Meta.DRAW.value: draw,
                SampleKey.COPY.value: copy,
                SampleKey.READ.value: read,
            }
            smp.update(zip(cols, b))
            if fields:
                for k, v in fields.items():
                    smp[k] = v[row]
            calls.append(pool.submit(call, smp, (s, i)))
        inflight.append((s, uses, calls, empty))

    futs: list[Future[Any]] = []
    failed: dict[int, Exception] = {}
    try:
        for _ in range(max(1, lookahead)):
            submit()
        while True:
            s, uses, futs, empty = inflight.popleft()
            outs = [f.result() for f in futs]
            submit()
            failed = {i: errors.pop((s, i)) for i in range(len(outs)) if (s, i) in errors}
            fails = list(failed)
            delivered = list(uses)
            zeroed: list[int] = []
            for i in fails:
                log.record(s, uses[i][0], repr(failed[i]))
            if fails:
                if len(fails) == len(outs) and pipe._on_failure is OnFailure.REPLACE:
                    if fails_out is not None:
                        fails_out.append(len(fails))
                    pipe._propose(s + 1)
                    yield s, {_LOST: len(fails), _CAUSE: failed[fails[0]]}
                    continue
                if len(fails) == len(outs):
                    # (nothing to zero either: the shape of an output is known from another's)
                    pipe._state["_refused"] = s
                    raise StepFailed(
                        f"forebay: every sample of step {s} failed in the Python function, so none "
                        "can replace them",
                        pipe._failed(s, s + 1),
                        s,
                    ) from failed[fails[0]]

                from forebay import _forebay

                # (replaced whole by another sample of the batch, as the engines do, and counted)
                subs = (
                    _forebay.substitutes([i in failed for i in range(len(outs))], len(outs), s)[0]
                    or []
                )
                zero = pipe._on_failure is OnFailure.ZERO
                for i in fails:
                    outs[i] = _zero_of(outs[subs[i]]) if zero else outs[subs[i]]
                    if zero:
                        zeroed.append(i)
                    else:
                        # Its identity: the sample the slot holds.
                        delivered[i] = uses[subs[i]]
            if empty:
                # The padding use gave the structure; nothing of it is delivered.
                fails, delivered = (
                    [],
                    [],
                )
            if fails_out is not None:
                fails_out.append(len(fails))
            t = time.perf_counter()
            # (default collate on a GPU stacks arrays straight into pinned memory)
            batch = (
                spec.collate(outs)
                if spec.collate is not None
                else default_collate(outs, pinned=dev is not None and dev.type == "cuda")
            )
            if empty:
                batch = _none_of(batch)
            if dev is not None:
                batch = _to_device(batch, dev)
            add_time("collate_s", t)
            if isinstance(batch, dict):
                rows, positions, epochs = (
                    np.asarray([u[:3] for u in delivered], np.int64).reshape(-1, 3).T.copy()
                )
                draws = np.asarray([u[4] for u in delivered], np.int64)
                for name, v in (
                    (Meta.ROW, rows),
                    (Meta.POSITION, positions),
                    (Meta.EPOCH, epochs),
                    (Meta.DRAW, draws),
                    (Meta.FAILURES, len(fails)),
                ):
                    batch.setdefault(name.value, v)
                if zeroed:
                    batch[_ZEROED] = zeroed
            pipe._propose(s + 1)
            yield s, batch
    finally:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        rpool.shutdown(wait=False, cancel_futures=True)
        # Drop read-ahead steps now (a cycle holds their buffers); drain again once the reader
        # stops.
        inflight.clear()
        # An error's traceback holds this frame, and these hold the error: without the cycle, the
        # failed sample's read buffer is freed with the error.
        futs, failed = [], {}
        errors.clear()
        for _ in range(2):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=10)


def _iter_fields(pipe: Pipeline, src: _forebay.RowSource) -> Generator[tuple[int, Any], None, None]:
    """Run a `Fields`-only pipeline: each step's uses from the source, its fields gathered by them.

    No blob is read and no function called, so a step is its uses: the source plans them as packed
    int64 columns on helper threads (the GIL released), `Tuning.python.steps_in_flight` steps ahead,
    and the batch is the fields gathered by the rows with NumPy."""
    from forebay import _resolve_fields

    fields = _resolve_fields(pipe) if pipe._fields else {}
    lib = pipe._lib
    partial = pipe.plan._last is Last.PARTIAL
    planner = pipe._state.get("_planner") if partial else None
    if partial and planner is None:
        planner = pipe._state["_planner"] = pipe._planner()
    fails_out = pipe._state.get("_fails")
    pipe._state.setdefault("python_stage", {"read_s": 0.0, "fn_s": 0.0, "collate_s": 0.0})

    def plan_step(s: int) -> tuple[int, NDArray]:
        cols = np.frombuffer(src.step_columns(s), np.int64).reshape(5, -1)
        n = cols.shape[1] if planner is None else min(int(planner.valid(s)), cols.shape[1])
        # Writable, and only the delivered uses: a partial epoch's real ones.
        return s, cols[:, :n].copy()

    _, _, ahead_n = knobs(pipe)
    pool = ThreadPoolExecutor(max_workers=max(1, ahead_n), thread_name_prefix="forebay-python-io")
    ahead: deque[Future[tuple[int, NDArray]]] = deque()
    s = pipe._start_step or 0
    try:
        while True:
            while len(ahead) < max(1, ahead_n):
                ahead.append(pool.submit(plan_step, s))
                s += 1
            step, cols = ahead.popleft().result()
            rows, positions, epochs, _, draws = cols
            batch: dict[str, Any] = {k: lib.device(v[rows]) for k, v in fields.items()}
            for name, v in (
                (Meta.ROW, rows),
                (Meta.POSITION, positions),
                (Meta.EPOCH, epochs),
                (Meta.DRAW, draws),
                (Meta.FAILURES, 0),
            ):
                batch.setdefault(name.value, v)
            if fails_out is not None:
                fails_out.append(0)
            pipe._propose(step + 1)
            yield step, batch
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


#: The rows of `RowSource.preview_columns`.
_USE = ("row", "position", "epoch", "copy", "draw")


def plan_view_python(pipe: Pipeline, steps: int, start: int | None) -> PlanView:
    """Return a python-stage pipeline's `PlanView`: each use's row, epoch, copy, draw key and bytes.

    Args:
        pipe: A pipeline with a `forebay.Python` source.
        steps: Number of steps to plan.
        start: First step (`None`: the pipeline's start step).
    """
    from forebay.plan_view import PlanView

    spec = pipe._python
    src = row_source(pipe, read_blobs=False)
    s0 = pipe._start_step if start is None else start
    counts, columns_of = (np.frombuffer(b, np.int64) for b in src.preview_columns(s0, steps))
    of = dict(zip(_USE, columns_of.reshape(len(_USE), -1)))
    step = np.arange(s0, s0 + steps, dtype=np.int64)
    # Fields alone read no blob.
    reads = spec is None or not isinstance(spec.fn, FieldsOf)
    size = np.zeros(len(of["row"]), np.int64)
    if reads and len(size):
        rows, at = np.unique(of["row"], return_inverse=True)
        size = np.asarray(src.row_bytes(rows.tolist()), np.int64)[at]
    index = np.repeat(np.arange(steps), counts)
    per_step = np.bincount(index, weights=size, minlength=steps)
    columns: dict[str, Sequence[Any] | NDArray] = {
        "step": step[index],
        "slot": np.arange(len(index)) - np.repeat(np.cumsum(counts) - counts, counts),
        **{k: of[k].copy() for k in ("position", "epoch", "row", "copy", "draw")},
        "bytes": size,
    }
    st: dict[str, Sequence[Any] | NDArray] = {
        "step": step,
        "samples": counts.copy(),
        "bytes": per_step,
        # Upper bound: reads before coalescing.
        "gets": counts.astype(np.float64) if reads else np.zeros(steps),
        "fetched": per_step,
    }
    return PlanView(
        columns,
        st,
        kind=ViewKind.ROWS,
        dataset_dir=pipe.plan.dataset._root,
        batch=pipe.plan.local_batch_size,
        shuffle=pipe.plan.shuffle,
        epoch_samples=src.len,
        ceiling=pipe._state.get("ceiling"),
    )
