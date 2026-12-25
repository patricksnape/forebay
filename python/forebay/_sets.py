"""Steps of random rows (`RandomRows`) and random output sizes (`RandomSize`).

Both draw something once per step, on every rank alike: how many rows each sample has, and which
size the images are. The native planner (`forebay._forebay.SetPlanner`) makes the steps and the
engines read them row by row. forebay's own stages run on the rows, and `grouped` then gives each
batch its `[samples, rows, ...]` shape, before the first function of the user's."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from forebay import _forebay
from forebay.units import RandomRows, RandomSize

if TYPE_CHECKING:
    from forebay import Pipeline, Plan
    from forebay.plan_view import PlanView

#: The batch key that carries a step's rows per sample to `grouped`; no batch is delivered with it.
COUNT = "_count"


def drawn(plan: Plan) -> bool:
    """Whether the plan draws its steps' rows per sample or their output size."""
    return isinstance(plan.units, RandomRows) or isinstance(plan.batching, RandomSize)


def check_plan(plan: Plan) -> None:
    """Raise unless the plan's other options apply to steps drawn this way.

    Raises:
        ValueError: One does not."""
    from forebay.units import Rows

    if not drawn(plan):
        return
    u = plan.units
    what = "units=forebay.RandomRows(...)"
    if not isinstance(u, RandomRows):
        what = "batching=forebay.RandomSize(...)"
        if u != Rows():
            raise ValueError(f"Plan({what}) takes units=forebay.Rows() or forebay.RandomRows(...)")
    others = ("weights", "epoch_size", "order")
    clash = [n for n in others if getattr(plan, n) is not None]
    if plan.batching is not None and not isinstance(plan.batching, RandomSize):
        clash.append("batching")
    if plan._window is not None:
        clash.append("a StorageWindow as shuffle")
    if clash:
        raise ValueError(
            f"Plan({what}) does not take {', '.join(f'{n}=' for n in clash)} (choose the rows with "
            "where= or rows=)"
        )


def check_pipeline(pipe: Pipeline) -> None:
    """Raise unless the pipeline's sources can be read in these steps.

    Raises:
        ValueError: A source cannot, or there is no image or tensor to read."""
    if not drawn(pipe.plan):
        return
    who = "RandomRows" if isinstance(pipe.plan.units, RandomRows) else "RandomSize"
    if pipe._decoders or pipe._bytes or pipe._python is not None or pipe._lists:
        raise ValueError(
            f"Pipeline: a plan with forebay.{who} reads forebay.Image, forebay.Tensor of one shape "
            "and forebay.Fields; read other columns in a .map function by batch['row']"
        )
    if pipe._image is None and not pipe._tensors:
        raise ValueError(
            f"Pipeline: a plan with forebay.{who} needs a forebay.Image or forebay.Tensor"
        )
    if pipe._image is None and isinstance(pipe.plan.batching, RandomSize):
        raise ValueError("Pipeline: forebay.RandomSize sizes images: read a forebay.Image")
    if any(ragged for *_, ragged, _ in pipe._tensors):
        raise ValueError(
            f"Pipeline: a plan with forebay.{who} reads tensors of one shape: a tensor with pad= "
            "does not have one"
        )


def check_stages(pipe: Pipeline) -> None:
    """Raise when a stage would mix the rows of different samples.

    Raises:
        ValueError: The stage, by name."""
    from forebay.augment import Augment, ColorJitter, RandomGrayscale
    from forebay.mixup import MixupStage
    from forebay.mosaic import MosaicStage

    if not isinstance(pipe.plan.units, RandomRows):
        for f in pipe._maps:
            for op in f.ops if isinstance(f, Augment) else ():
                if isinstance(op, (ColorJitter, RandomGrayscale)) and op.same_in_sample:
                    raise ValueError(
                        f"forebay.{type(op).__name__}(same_in_sample=): the images of a sample are "
                        "those of Plan(units=forebay.RandomRows(...))"
                    )
        return
    for f in pipe._maps:
        if isinstance(f, (MixupStage, MosaicStage)):
            name = type(f).__name__.removesuffix("Stage")
            raise ValueError(
                f"forebay.{name} mixes the images of a batch, which with RandomRows belong to "
                "different samples: mix whole samples in a .map function"
            )


def planner(pipe: Pipeline) -> _forebay.SetPlanner:
    """The plan's steps, made once per plan."""
    from forebay.spec import _groups, compile_weights
    import forebay
    from forebay import _working

    plan = pipe.plan
    assert isinstance(plan.dataset, forebay.Dataset)
    got = plan.__dict__.get("_set_planner")
    if got is not None:
        return got  # type: ignore[no-any-return]
    u, b = plan.units, plan.batching
    count, most = (1, 1), None
    need = isinstance(u, RandomRows) or plan.where is not None or plan.rows is not None
    attrs = pipe._attributes() if need else None
    n = len(plan.dataset) if attrs is None else attrs.rows
    rows = np.arange(n, dtype=np.uint64)
    if attrs is not None and (plan.where is not None or plan.rows is not None):
        keep = None if plan.rows is None else _working.selection(plan.rows, attrs.rows)
        rows = rows[np.asarray(compile_weights(attrs, plan.where, None, keep=keep)) > 0]
    if not len(rows):
        raise ValueError("Plan(where=, rows=): no row is left")
    if isinstance(u, RandomRows):
        assert attrs is not None
        count, most = u._range, u.max_rows
        codes, _, _ = _groups(attrs, u.group)
        if codes is None:
            raise ValueError(f"RandomRows({u.group!r}): a column of one value per row, not of tags")
        of = np.asarray(codes)[rows.astype(np.int64)]
        by = np.argsort(of, kind="stable")
        rows, of = rows[by], of[by]
        cuts = np.flatnonzero(np.diff(of)) + 1
        starts = np.concatenate([[0], cuts, [len(rows)]]).astype(np.uint64)
    else:
        starts = np.arange(len(rows) + 1, dtype=np.uint64)
    got = _forebay.SetPlanner(
        np.ascontiguousarray(rows),
        starts,
        count,
        plan.local_batch_size,
        max_rows=most,
        sizes=len(b.sizes) if isinstance(b, RandomSize) else 1,
        seed=plan.seed,
        dp_size=plan.world_size,
        dp_rank=plan.rank,
        shuffle=plan.shuffle.value,
        draws=plan.draws.value,
        last=plan._last.value,
        replacement=isinstance(u, RandomRows) and u.replacement,
    )
    object.__setattr__(plan, "_set_planner", got)
    return got


def grouped(batch: dict[str, Any]) -> dict[str, Any]:
    """`batch` with each value of one entry per row given its samples: `[samples, rows, ...]`.

    A value of another length is the batch's own and stays as it is."""
    count = batch.pop(COUNT, None)
    if count is None:
        return batch
    n = len(batch["row"])
    return {k: _grouped(v, n, count) for k, v in batch.items()}


def _grouped(v: Any, n: int, count: int) -> Any:
    if isinstance(v, dict):
        return {k: _grouped(x, n, count) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        if len(v) != n:
            return v
        return type(v)(v[i : i + count] for i in range(0, n, count))
    shape = getattr(v, "shape", None)
    if not shape or shape[0] != n:
        return v
    to = [n // count, count, *(int(x) for x in shape[1:])]
    if isinstance(v, (_forebay.GpuTensor, _forebay.HostTensor)):
        return v.reinterpret(v.dtype, to)
    return v.reshape(to)


def view(pipe: Pipeline, steps: int, start: int | None) -> PlanView:
    """What this rank reads in `steps` steps from `start`: one entry per row read."""
    from forebay.options import ViewKind
    from forebay.plan_view import PlanView

    plan, src = pipe.plan, planner(pipe)
    s0 = pipe._start_step if start is None else start
    columns: dict[str, Any] = {k: np.asarray(v) for k, v in src.tables(steps, s0).items()}
    step = np.arange(s0, s0 + steps, dtype=np.int64)
    at = columns["step"] - s0
    size = _row_bytes(pipe, columns["row"])
    per_step = np.bincount(at, weights=size, minlength=steps)
    rows = np.bincount(at, minlength=steps)
    per_sample = np.asarray([src.step(int(s))[0] for s in step], np.int64)
    if not isinstance(plan.batching, RandomSize):
        del columns["size"]
    columns["bytes"] = size
    return PlanView(
        columns,
        {
            "step": step,
            "samples": rows // per_sample,
            "rows": rows,
            "bytes": per_step,
            # Upper bound: reads before coalescing.
            "gets": rows.astype(np.float64),
            "fetched": per_step,
        },
        kind=ViewKind.ROWS,
        dataset_dir=plan.dataset._root,
        batch=plan.local_batch_size,
        shuffle=plan.shuffle,
        epoch_samples=src.epoch_samples(0),
        ceiling=pipe._state.get("ceiling"),
    )


def _row_bytes(pipe: Pipeline, rows: Any) -> Any:
    """The stored bytes of each of `rows`, over the columns the pipeline reads."""
    from forebay import _routing

    route = _routing.sources(pipe)
    columns = [c for s in route for c in s.columns if s.content is not _routing.Content.FIELDS]
    if not columns or not len(rows):
        return np.zeros(len(rows), np.int64)
    ds = pipe.plan.dataset
    src = _forebay.RowSource(
        ds._root,
        1,
        list(dict.fromkeys(columns)),
        read_blobs=False,
        endpoint=ds.endpoint,
        region=ds.region,
    )
    unique, at = np.unique(rows, return_inverse=True)
    return np.asarray(src.row_bytes(unique.tolist()), np.int64)[at]
