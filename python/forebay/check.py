"""`Pipeline.check()`: problems with a pipeline's spec and plan, found before reading a byte.

Three levels:
- spec checks (instant; attributes and the compiled spec only): rules that cannot be met by the
  data (groups too small for PerBatch k, Homogeneous groups smaller than a batch, Distinct groups
  with more uses than there are steps), weights that need more reuse than the window allows,
  `where` keeping almost nothing, window settings that defeat themselves. These also run (as
  Python warnings, errors included) when iteration starts, and do not stop it.
- column and memory checks (`check()` only): fields and texts that cannot be delivered, labels
  outside `Mixup(num_classes=)`, and buffers larger than the memory that is free.
- plan checks (`plan=True`; plan_view over `steps`, no IO): the share of batches that meet the rule
  as planned (an error below the rule's `min_share`), GETs per sample on remote sources, over-reads,
  and patch padding. For packed documents with a loss mask they also count the documents packing
  cuts and those that lose every supervised target to the cut, which reads the document index and
  the cut documents' loss masks. They also cover batches that mix their labels badly, labels that
  are missing, and local files that are gone (`os.stat`, on up to `FILES_CHECKED` of them).

Every finding carries a measured number and the change that addresses it. `check()` raises
`CheckFailed` when it finds an error, unless `raise_on=None`.
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from forebay import errors
from forebay._typing import F64, I64, NDArray
from forebay.options import RulePolicy, Severity
from forebay.spec import Distinct, Homogeneous, PerBatch, Rule

if TYPE_CHECKING:
    from forebay import Pipeline, Plan

GETS_PER_SAMPLE_MAX = 0.5
"""Remote plans above this many GETs per sample are reported."""

FILES_CHECKED = 10_000
"""The local files `check()` looks for: all of a smaller dataset's, or this many spread over it."""


@dataclass
class Issue:
    """One problem `Pipeline.check()` found: what it is, the measured number, and the fix.

    Args:
        severity: `Severity.ERROR` (the spec cannot do what it says), `Severity.WARNING` (costly or
            degraded) or `Severity.INFO`.
        title: One-line name of the problem.
        detail: The measured number or setting behind it.
        fix: The change that addresses it (empty: none to suggest).
    """

    severity: Severity
    title: str
    detail: str
    fix: str = ""

    def __str__(self) -> str:
        s = f"[{self.severity.value}] {self.title}: {self.detail}"
        return s + (f"\n    fix: {self.fix}" if self.fix else "")


class CheckReport(list[Issue]):
    """The `Issue`s `Pipeline.check()` found, worst first (errors, then warnings, then info)."""

    def __str__(self) -> str:
        """Return one line per issue, with its fix indented below, or "check: no problems found"."""
        if not self:
            return "check: no problems found"
        return "\n".join(str(i) for i in self)

    @property
    def errors(self) -> list[Issue]:
        """The issues with `Severity.ERROR`."""
        return [i for i in self if i.severity is Severity.ERROR]


_ORDER = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}


def _units_and_groups(pipe: Pipeline) -> tuple[F64 | None, Rule | None, I64 | None]:
    """(expected uses per unit, rule, group code per unit or None) of the pipeline's spec."""
    weights, rule, policy, groups = pipe._spec()
    p = pipe.plan
    w = None if weights is None else np.asarray(weights, float)
    g = None if groups is None else np.asarray(groups, np.int64)
    return w, (p._rule if isinstance(p._rule, Rule) else None), g


def _tuning_issues(pipe: Pipeline) -> list[Issue]:
    """Tuning sections set for engines the pipeline does not have.

    They are ignored, which is almost always a slip: an image pool on a video pipeline measured no
    pool at all."""
    from forebay.tuning import _lanes

    t = getattr(pipe, "_tuning", None)
    if t is None:
        return []
    lanes = _lanes(pipe)
    want = {
        "image": {"image"},
        "video": {"video"},
        "tensor": {"tensor"},
        "python": {"python"},
        "pools": {"audio", "patches", "tensor", "windows"},
    }
    out: list[Issue] = []
    for name, needs in want.items():
        sec = getattr(t, name)
        if sec != type(sec)() and not (lanes & needs):
            out.append(
                Issue(
                    Severity.WARNING,
                    f"tuning.{name} is ignored",
                    f"{sec} is set, but the pipeline has no {' or '.join(sorted(needs))} engine",
                    "set the section of the engine the pipeline has "
                    f"({', '.join(sorted(lanes)) or 'none'})",
                )
            )
    texts = set(pipe._text_outputs()) if hasattr(pipe, "_text_outputs") else set()
    for k in sorted(set(t.text) - texts):
        out.append(
            Issue(
                Severity.WARNING,
                f"tuning.text[{k!r}] is ignored",
                f"no forebay.Text source tokenizes into {k!r}"
                + (f" (they write {sorted(texts)})" if texts else ""),
                "key Tuning(text=...) by the tokens' key, forebay.keys.tokens_of(name)",
            )
        )
    return out


def _rank_issues(plan: Plan) -> list[Issue]:
    """A plan given no `world_size`, in a `torch.distributed` group of several processes."""
    from forebay import _NotGiven

    dist = sys.modules.get("torch.distributed")
    if (
        not isinstance(plan.world_size, _NotGiven)
        or dist is None
        or not dist.is_available()
        or not dist.is_initialized()
    ):
        return []
    n = dist.get_world_size()
    if n < 2:
        return []
    return [
        Issue(
            Severity.WARNING,
            "every process reads the same samples",
            f"torch.distributed runs {n} processes and the plan was given no world_size",
            "pass Plan(world_size=torch.distributed.get_world_size(), "
            "rank=torch.distributed.get_rank()), or world_size=1 to give every process the same "
            "samples",
        )
    ]


def _column_issues(pipe: Pipeline) -> list[Issue]:
    """Fields and texts that cannot be delivered, and labels a Mixup cannot take."""
    from forebay import _resolve_fields
    from forebay.text import Text, column_array

    out: list[Issue] = []

    def attempt(title: str, fix: str, read: Callable[[], object]) -> None:
        try:
            read()
        except ValueError as e:
            out.append(Issue(Severity.ERROR, title, str(e), fix))

    if pipe._fields:
        attempt(
            "a field cannot be read",
            "correct the name in forebay.Fields(...)",
            lambda: _resolve_fields(pipe),
        )
    for m in pipe._maps:
        if isinstance(m, Text):
            source, column = m.source or pipe.plan.dataset, m.column
            attempt(
                "a text cannot be read",
                "correct the name in forebay.Text(...)",
                lambda: column_array(source, column),
            )
    if not out:
        attempt(
            "labels do not fit Mixup's num_classes",
            "set Mixup(num_classes=) to the number of classes",
            pipe._check_mixup_labels,
        )
    return out


def _memory_issues(pipe: Pipeline) -> list[Issue]:
    """Buffers that do not fit in the memory that is free now."""
    from forebay.resources import Place, resources, size_of

    rep = resources(pipe)
    out: list[Issue] = []
    for name, places in (("host", (Place.HOST, Place.PINNED)), ("GPU", (Place.GPU,))):
        free = rep.available[places[0]]
        if free is None:
            continue
        uses = [u for u in rep.uses if u.place in places]
        first, most = sum(u.bytes for u in uses if u.up_front), sum(u.bytes for u in uses)
        if most <= free:
            continue
        big = max(uses, key=lambda u: u.bytes)
        never = first > free
        out.append(
            Issue(
                Severity.ERROR if never else Severity.WARNING,
                f"not enough {name} memory",
                "the pipeline "
                + (
                    f"needs {size_of(first)} to start"
                    if never
                    else f"holds up to {size_of(most)} while it runs"
                )
                + f", and {size_of(free)} is free. The largest part is the {big.engine} "
                f"{big.what}, {size_of(big.bytes)}",
                f"a smaller batch or image, or a lower {big.knob}; print(pipe.resources()) "
                "lists every buffer",
            )
        )
    return out


def _file_issues(plan: Plan) -> list[Issue]:
    """Files modified since the dataset was indexed (of the few whose times the manifest has).

    The samples of one whose size changed fail."""
    from forebay import Dataset, SourceKind
    from forebay import _manifest as M

    ds = plan.dataset
    if not isinstance(ds, Dataset) or ds.kind is not SourceKind.MANIFEST or "://" in ds._root:
        return []
    files = M.rewritten_files(M.read_meta(ds._root.rstrip("/") + "/_forebay"))
    if not files:
        return []
    return [
        Issue(
            Severity.WARNING,
            "files modified since the dataset was indexed",
            f"{files[0]} and others may hold other data than their index says",
            "index the dataset again; if the files were only copied or touched, ignore this",
        )
    ]


def _gone_issues(plan: Plan) -> list[Issue]:
    """Local files of the dataset that no longer exist."""
    from forebay import Dataset, SourceKind
    from forebay._manifest import objects_at, read_manifest

    ds = plan.dataset
    if not isinstance(ds, Dataset) or ds.kind is not SourceKind.MANIFEST or "://" in ds._root:
        return []
    root = ds._root.rstrip("/")
    _, objects, meta = read_manifest(root)
    paths = objects_at(objects, str(meta["dataset_uri"]), root)
    paths = [os.path.join(os.sep, p) for p in paths if "://" not in p]
    if len(paths) > FILES_CHECKED:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, FILES_CHECKED).astype(int)]
    gone = [p for p in paths if not os.path.exists(p)]
    if not gone:
        return []
    of = f"{len(gone):,} of the {len(paths):,} files looked for"
    return [
        Issue(
            Severity.WARNING,
            "files are missing",
            f"{of} do not exist, such as {gone[0]}",
            "restore them or index the dataset again; a sample that cannot be read is replaced by "
            "another of its batch",
        )
    ]


def _unreadable_issues(pipe: Pipeline) -> list[Issue]:
    """Rows whose image or video could not be read when it was indexed: recorded as 0 x 0."""
    from forebay import _forebay

    source = pipe._image or pipe._video
    if source is None or pipe._units is not None:
        return []
    a = pipe._attributes()
    names = _forebay.size_columns(source.column, list(a.keys()))
    if names is None:
        return []
    width = np.asarray(a[names[0]])
    w = pipe._spec()[0]
    kept = np.ones(len(width), bool) if w is None or len(w) != len(width) else w > 0
    n = int(np.count_nonzero((width == 0) & kept))
    if not n:
        return []
    return [
        Issue(
            Severity.WARNING,
            "files that could not be read",
            f"{n:,} of {np.count_nonzero(kept):,} rows have a missing or damaged file, found when "
            "the dataset was indexed; each is replaced by another sample of its batch",
            f"Plan(where={names[0] + ' > 0'!r}) leaves them out, or repair the files and index "
            "again",
        )
    ]


def _missing_label_issues(pipe: Pipeline) -> list[Issue]:
    """Delivered category columns with missing values among the rows the plan keeps."""
    from forebay.options import AttrKind

    out: list[Issue] = []
    chosen = dict(pipe._missing)
    fields = [f for f in pipe._fields if f not in chosen]
    if not fields or pipe._units is not None:
        return out
    a = pipe._attributes()
    w = pipe._spec()[0]
    for f in fields:
        if f not in a or a.kinds.get(f) is not AttrKind.CATEGORY:
            continue
        codes = np.asarray(a[f])
        kept = np.ones(len(codes), bool) if w is None or len(w) != len(codes) else w > 0
        n = int(np.count_nonzero((codes < 0) & kept))
        if n:
            out.append(
                Issue(
                    Severity.WARNING,
                    f"{f!r} has missing values",
                    f"{n:,} of {np.count_nonzero(kept):,} rows have none and deliver -1, which a "
                    "loss may reject or count as a class",
                    f"Plan(where={f + ' != None'!r}) drops them; "
                    f"forebay.Fields({f!r}, missing=-100) suits a loss that ignores -100",
                )
            )
    return out


def _order_issues(pipe: Pipeline) -> list[Issue]:
    """An order that mixes the labels badly, or a batch that must repeat samples."""
    from forebay.options import Shuffle, Verdict
    from forebay.quality import mixing

    plan = pipe.plan
    out: list[Issue] = []
    n = pipe._view(steps=1).epoch_samples
    if 0 < n < plan.global_batch_size:
        out.append(
            Issue(
                Severity.WARNING,
                "the batch is larger than an epoch",
                f"batches of {plan.global_batch_size:,} from epochs of {n:,} samples repeat "
                "samples within a batch",
                "a smaller Plan(global_batch_size=), or last=forebay.Last.PARTIAL for evaluation",
            )
        )
    m = mixing(pipe)
    if m is None or m.verdict is not Verdict.POOR:
        return out
    stored = plan.shuffle is Shuffle.NONE and plan._window is None
    detail = f"{m.detail}: plan.quality() has the details"
    if stored:
        detail += "; the plan reads in storage order, which suits evaluation but not training"
    severity = Severity.INFO if stored else Severity.WARNING
    out.append(Issue(severity, "batches mix badly", detail, m.fix))
    return out


def _spec_checks(pipe: Pipeline) -> list[Issue]:
    out: list[Issue] = _tuning_issues(pipe) if hasattr(pipe, "_text_outputs") else []
    p = pipe.plan
    out += _rank_issues(p)
    out += _file_issues(p)
    w, rule, groups = _units_and_groups(pipe)
    win = p._window
    if w is not None:
        kept = (w > 0).mean()
        if kept < 0.01 and p.where is not None:
            out.append(
                Issue(
                    Severity.WARNING,
                    "where keeps almost nothing",
                    f"{kept:.2%} of {len(w)} units have weight > 0",
                    "check the where= expression",
                )
            )
        mx = float(w.max())
        reuse = win.reuse if win is not None else 1
        if mx > 1.5 and win is None:
            out.append(
                Issue(
                    Severity.WARNING,
                    "oversampling costs reads",
                    f"some units are used up to {mx:.1f}x per epoch; without a window plan each "
                    "use is another read",
                    f"Plan(shuffle=forebay.StorageWindow(reuse={min(16, math.ceil(mx))})): a read "
                    f"serves up to `reuse` uses",
                )
            )
        elif win is not None and mx > reuse:
            out.append(
                Issue(
                    Severity.INFO,
                    "weights above the reuse budget",
                    f"max {mx:.1f} uses per epoch vs reuse {reuse}: units above it are read "
                    f"{math.ceil(mx / reuse)}x per epoch",
                    f"StorageWindow(reuse={math.ceil(mx)}) reads each once",
                )
            )
        ess = w.sum() ** 2 / max((w**2).sum(), 1e-12)
        if ess < 0.05 * (w > 0).sum():
            out.append(
                Issue(
                    Severity.INFO,
                    "weights concentrate the epoch",
                    f"effective sample size {ess:.0f} of {(w > 0).sum()} kept units",
                    "fine if intended (e.g. strong balancing); check Balance(alpha=...)",
                )
            )
    if rule is not None and groups is not None:
        uses = w if w is not None else np.ones(len(groups))
        total = uses.sum()
        steps = total / p.global_batch_size
        gu = np.bincount(groups, weights=uses)
        gu = gu[gu > 0]
        if isinstance(rule, Distinct):
            over = gu[gu > steps]
            if len(over):
                share = float((over - steps).sum() / total)
                out.append(
                    Issue(
                        Severity.ERROR if rule.policy is RulePolicy.STRICT else Severity.WARNING,
                        "Distinct cannot hold",
                        f"{len(over)} {rule.attr!r} values have more uses per epoch "
                        f"({over.max():.0f}) than there are steps ({steps:.0f}): >= {share:.1%} of "
                        "uses must share a batch",
                        "lower those values' weights (Balance) or use a coarser attribute",
                    )
                )
            if len(gu) < p.global_batch_size:
                out.append(
                    Issue(
                        Severity.ERROR,
                        "Distinct cannot hold",
                        f"{len(gu)} {rule.attr!r} values < batch {p.global_batch_size}",
                        "a smaller batch or another attribute",
                    )
                )
        elif isinstance(rule, Homogeneous):
            small = gu[gu < p.global_batch_size]
            if len(small):
                out.append(
                    Issue(
                        Severity.WARNING,
                        "Homogeneous leftovers",
                        f"{len(small)} of {len(gu)} {rule.attr!r} values have fewer uses per epoch "
                        f"than a batch ({p.global_batch_size}): {small.sum() / total:.1%} of uses "
                        "cannot fill a batch of their own",
                        "merge small groups (derive a coarser attribute) or "
                        "policy=forebay.RulePolicy.RELAX",
                    )
                )
        elif isinstance(rule, PerBatch):
            k = rule.k
            if p.global_batch_size % k:
                out.append(
                    Issue(
                        Severity.ERROR,
                        "PerBatch k does not divide the batch",
                        f"k={k}, batch {p.global_batch_size}",
                        f"a batch that is a multiple of {k}",
                    )
                )
            few = gu[gu < k]
            if len(few):
                out.append(
                    Issue(
                        Severity.WARNING,
                        "PerBatch groups below k",
                        f"{len(few)} {rule.attr!r} values have fewer than k={k} uses per epoch "
                        f"({few.sum() / total:.1%} of uses)",
                        "drop them with where= or lower k",
                    )
                )
            if len(gu) < p.global_batch_size // max(k, 1):
                out.append(
                    Issue(
                        Severity.ERROR,
                        "PerBatch cannot hold",
                        f"{len(gu)} {rule.attr!r} values < {p.global_batch_size // k} needed per "
                        "batch",
                        "lower the batch or k",
                    )
                )
    if win is not None:
        if win.block_mb * 2 > win.pool_mb:
            out.append(
                Issue(
                    Severity.WARNING,
                    "window holds few blocks",
                    f"pool {win.pool_mb} MB / block {win.block_mb} MB: a window mixes at most "
                    f"{max(1, win.pool_mb // max(win.block_mb, 1))} blocks (low diversity, rules "
                    "fail)",
                    "StorageWindow(pool_mb >= 8 x block_mb)",
                )
            )
    # Plan.check passes a stand-in without one.
    tuning = getattr(pipe, "_tuning", None)
    gpu_pool_mb = (tuning.image.gpu_pool_mb or 0) if tuning is not None else 0
    if win is not None and gpu_pool_mb:
        if gpu_pool_mb < 4 * win.pool_mb:
            out.append(
                Issue(
                    Severity.WARNING,
                    "GPU decoded pool smaller than a window",
                    f"gpu_pool_mb={gpu_pool_mb} for windows of {win.pool_mb} MB compressed: "
                    "decoded images are ~4-10x their JPEG bytes and a unit's uses spread over its "
                    "window, so most reuses miss",
                    f"forebay.tuning.Image(gpu_pool_mb >= {8 * win.pool_mb}) or a smaller pool_mb",
                )
            )
        if win.reuse <= 1 and (w is None or float(np.max(w)) <= 1):
            out.append(
                Issue(
                    Severity.INFO,
                    "GPU decoded pool without reuse",
                    "every unit is used once per read: the pool only adds whole-image decodes",
                    "StorageWindow(reuse > 1) with oversampling weights, or no pool "
                    "(forebay.tuning.Image(gpu_pool_mb=0))",
                )
            )
    cut = 1 if pipe._patches is not None else pipe._box_uses
    most = cut if isinstance(cut, int) else int(cut.max(initial=1))
    if most > 1 and win is None:
        out.append(
            Issue(
                Severity.INFO,
                "patches re-read their image",
                f"up to {most} patches per image, each reading and decoding its file",
                f"Plan(shuffle=forebay.StorageWindow(reuse={min(most, 8)})) reads an image once "
                "for several of them",
            )
        )
    if pipe._patches is not None and pipe._patches.samples > 1 and win is None:
        out.append(
            Issue(
                Severity.INFO,
                "patches re-read their volume",
                f"{pipe._patches.samples} patches per volume, each reading its chunks",
                f"Plan(shuffle=forebay.StorageWindow(reuse={pipe._patches.samples})) reads a "
                "volume once for all of them",
            )
        )
    return out


def _rule_share(
    rule: Rule | None, groups: I64 | None, sm: Mapping[str, NDArray], key: str
) -> float | None:
    """Share of the viewed batches that meet `rule` (group codes per unit, plan_view samples)."""
    if rule is None or groups is None or key not in sm:
        return None
    steps = np.asarray(sm["step"])
    g = groups[np.asarray(sm[key], np.int64)]
    ok: list[bool] = []
    for s in np.unique(steps):
        b = g[steps == s]
        u, c = np.unique(b, return_counts=True)
        if isinstance(rule, Distinct):
            ok.append(len(u) == len(b))
        elif isinstance(rule, Homogeneous):
            ok.append(len(u) == 1)
        elif isinstance(rule, PerBatch):
            ok.append(bool((c == rule.k).all()))
    return float(np.mean(ok)) if ok else None


def _plan_checks(pipe: Pipeline, steps: int) -> list[Issue]:
    out: list[Issue] = []
    view = pipe._view(steps=steps)
    sm, st = view.samples, view.steps
    w, rule, groups = _units_and_groups(pipe)
    # Rule groups are per planned unit (the row, for images).
    key = "unit" if "unit" in sm else "row"
    share = _rule_share(rule, groups, sm, key)
    if share is None and "well_formed" in st and len(st["well_formed"]):
        share = float(np.mean(st["well_formed"]))
    if share is not None and rule is not None and share < rule.min_share:
        out.append(
            Issue(
                Severity.ERROR,
                f"{type(rule).__name__} rule met in {share:.1%} of batches",
                f"over {len(np.unique(sm['step']))} planned steps, below "
                f"min_share={rule.min_share:g} (policy {rule.policy!r})",
                "smaller StorageWindow(block_mb) or larger pool_mb mixes more groups per window; "
                f"or a coarser attribute; or {type(rule).__name__}(..., min_share=...) to accept "
                "the plan",
            )
        )
    remote = "://" in pipe.plan.dataset._root
    s = view.summary()
    gps = s.get("gets_per_sample")
    if remote and gps is not None and gps > GETS_PER_SAMPLE_MAX:
        out.append(
            Issue(
                Severity.WARNING,
                "many requests per sample",
                f"{gps:.2f} GETs per sample on {pipe.plan.dataset._root} (each ~20-50 ms on object "
                "storage)",
                "Plan(shuffle=forebay.StorageWindow(...)) or shuffle=forebay.Runs(k) merges reads; "
                "pipe.tradeoffs() compares them",
            )
        )
    over = s.get("over_read")
    if over is not None and over > 1.0:
        out.append(
            Issue(
                Severity.INFO,
                "reads fetch more than samples use",
                f"fetched bytes are {over + 1:.1f}x the samples' bytes",
                "smaller blocks or clip windows",
            )
        )
    tk = pipe._tokens
    if tk is not None and tk.packing is not None and tk.loss_mask:
        out += _cut_issues(pipe, tk.seq_len)
    if pipe._patches is not None and "start_d" in sm:
        # Patches whose box leaves the volume (padded voxels).
        from forebay import _forebay

        args, kw = pipe._patch_args()
        planner = _forebay.PatchPlanner(*args, **kw)
        size = pipe._patches.size
        pad = 0
        for i in range(len(sm["row"])):
            dims = planner.volume(int(sm["row"][i]))[2]
            pad += any(int(sm[f"start_{a}"][i]) + size[k] > dims[k] for k, a in enumerate("dhw"))
        if pad:
            out.append(
                Issue(
                    Severity.INFO,
                    "padded patches",
                    f"{pad / len(sm['row']):.1%} of patches extend past their volume (padded with "
                    "pad_value)",
                    "smaller patches or resample volumes at ingest",
                )
            )
    return out


def _cut_issues(pipe: Pipeline, seq_len: int) -> list[Issue]:
    """The documents `DocumentPacking` cuts to a sample, and those keeping no supervised target."""
    from forebay import _forebay

    planner = pipe._planner()
    assert isinstance(planner, _forebay.TokenPlanner)
    documents, cut, lost = planner.cuts()
    if lost:
        return [
            Issue(
                Severity.WARNING,
                "packing cuts away every supervised target",
                f"{lost} of {documents} documents are longer than a sample ({seq_len + 1} ids) and "
                f"no target they keep counts in the loss ({cut} documents are cut in all)",
                "a larger seq_len, or shorter prompts when preparing the data (cut the prompt, "
                "keep the answer), or leave these documents out",
            )
        ]
    if cut:
        return [
            Issue(
                Severity.INFO,
                "packing cuts long documents",
                f"{cut} of {documents} documents are longer than a sample ({seq_len + 1} ids): "
                "their ids past it are never delivered",
                "a larger seq_len keeps them whole",
            )
        ]
    return []


def check(
    pipe: Pipeline,
    plan: bool = True,
    steps: int = 300,
    raise_on: Severity | None = Severity.ERROR,
) -> CheckReport:
    """Check a pipeline's spec, and optionally its plan, before reading a byte.

    Spec, column and memory checks read the attributes and the compiled spec only. Plan checks run
    `plan_view` over `steps` planned steps (no IO). They are skipped when another check found an
    error.

    Args:
        pipe: The pipeline to check.
        plan: Also run the plan checks.
        steps: Planned steps the plan checks cover.
        raise_on: Raise `CheckFailed` when an issue is this severe or worse: `Severity.ERROR` (the
            default), `Severity.WARNING` for a strict run, or `None` to only return the report.

    Returns:
        A `CheckReport`, worst issue first. `print` shows it.

    Raises:
        CheckFailed: An issue reached `raise_on`.
    """
    issues = _spec_checks(pipe)
    # (Plan.check passes a stand-in without sources)
    if hasattr(pipe, "_text_outputs"):
        issues += _column_issues(pipe) + _memory_issues(pipe)
    if plan and not any(i.severity is Severity.ERROR for i in issues):
        issues += _plan_checks(pipe, steps)
        issues += _order_issues(pipe) + _missing_label_issues(pipe)
        issues += _unreadable_issues(pipe) + _gone_issues(pipe.plan)
    rep = CheckReport(sorted(issues, key=lambda i: _ORDER[i.severity]))
    if raise_on is not None:
        raise_on = Severity.of(raise_on, "check(raise_on=)")
        if any(_ORDER[i.severity] <= _ORDER[raise_on] for i in rep):
            raise errors.CheckFailed(rep)
    return rep


def warn_on_start(pipe: Pipeline) -> None:
    """Emit the spec checks as Python warnings, at iteration start.

    Errors and warnings are both reported as warnings and do not stop iteration (`check()` raises on
    errors); a check that itself fails is skipped.

    Args:
        pipe: The pipeline starting to iterate.
    """
    import warnings

    try:
        issues = _spec_checks(pipe)
    except Exception:
        # Checks must never stop a pipeline that would otherwise run.
        return
    for i in issues:
        if i.severity in (Severity.ERROR, Severity.WARNING):
            warnings.warn(
                f"forebay: {i.title}: {i.detail}" + (f" (fix: {i.fix})" if i.fix else ""),
                stacklevel=3,
            )
