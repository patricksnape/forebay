"""What a token budget trains on, worked out before training: `Pipeline.token_budget(tokens)`.

    budget = pipe.token_budget(2_000_000_000)  # reads only the manifest and the document index
    print(budget.text())  # steps, and each source's samples, tokens and passes
    budget.sources[0].passes

With `forebay.Tokens(loss_mask=True)`, each source's supervised targets come too: the method then
reads the loss masks once (one byte per id).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from forebay import Pipeline


@dataclass(frozen=True)
class SourceBudget:
    """One source's part of a token budget.

    Args:
        name: The source: its value of the `Mixture`'s attribute, or `"all"` for a plan without one.
        samples: Its samples (windows, or packed samples) in the budget's steps.
        tokens: Its input tokens: `samples * seq_len` (a packed sample's padding included).
        share: Its share of the budget's samples.
        passes: Its passes over its own data: `samples` over its samples per pass. A source weighted
            up repeats (passes above 1), each pass in a fresh order.
        supervised: The targets its samples count in the loss, with `forebay.Tokens(loss_mask=True)`
            (else None): `passes` times the supervised targets of one pass over the source in its
            stored order.
    """

    name: str
    samples: int
    tokens: int
    share: float
    passes: float
    supervised: int | None = None

    @property
    def supervised_share(self) -> float | None:
        """Share of its input tokens whose target counts in the loss (None without a loss mask)."""
        if self.supervised is None:
            return None
        return self.supervised / self.tokens if self.tokens else 0.0


@dataclass(frozen=True)
class TokenBudget:
    """What a pipeline delivers over a token budget (`Pipeline.token_budget(tokens)`).

    Args:
        asked: The budget asked for, in input tokens over all ranks.
        steps: The fewest global steps whose delivered samples hold at least `asked` tokens, across
            epoch boundaries. Each step delivers `global_batch_size * seq_len` tokens, but under
            `Last.PARTIAL` an epoch's last step delivers only the epoch's remaining samples. With a
            limit on the epochs, at most their steps.
        epochs: The pipeline's epochs those steps make (`steps` over `plan.steps(e)`, counting each
            epoch's own).
        sources: Each source's samples, tokens, passes and supervised targets.
        shortfall: The tokens asked for that the limited epochs do not deliver (0: the budget is
            reached).
    """

    asked: int
    steps: int
    epochs: float
    sources: tuple[SourceBudget, ...]
    shortfall: int = 0

    @property
    def tokens(self) -> int:
        """Input tokens of the budget's steps (at most `steps * global_batch_size * seq_len`)."""
        return sum(s.tokens for s in self.sources)

    @property
    def supervised(self) -> int | None:
        """The targets that count in the loss over every source (None without a loss mask)."""
        if any(s.supervised is None for s in self.sources):
            return None
        return sum(int(s.supervised or 0) for s in self.sources)

    def text(self) -> str:
        """Return the budget as text: the steps and epochs, then one line per source."""
        lines = [
            f"token budget: {_count(self.asked)} tokens = {self.steps} steps ({self.epochs:.2f} "
            f"epochs), {_count(self.tokens)} tokens delivered"
        ]
        if self.shortfall:
            lines.append(
                f"  short by {_count(self.shortfall)} tokens: the epochs end before the budget"
            )
        w = max((len(s.name) for s in self.sources), default=6)
        sup = self.supervised is not None
        head = f"  {'source':<{w}}  {'samples':>10}  {'tokens':>8}  {'share':>6}  {'passes':>7}"
        lines.append(head + ("  supervised" if sup else ""))
        for s in self.sources:
            line = (
                f"  {s.name:<{w}}  {s.samples:>10}  {_count(s.tokens):>8}  {s.share:>6.1%}  "
                f"{s.passes:>7.2f}"
            )
            if sup:
                line += f"  {_count(int(s.supervised or 0)):>8} ({s.supervised_share or 0.0:.0%})"
            lines.append(line)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.text()

    def as_dict(self) -> dict[str, Any]:
        """Return the budget as plain values (for JSON)."""
        return {
            "asked": self.asked,
            "steps": self.steps,
            "epochs": self.epochs,
            "tokens": self.tokens,
            "shortfall": self.shortfall,
            "sources": [
                dict(s.__dict__, supervised_share=s.supervised_share) for s in self.sources
            ],
        }


def _count(n: int) -> str:
    """`n` in thousands, millions or billions."""
    for unit, scale in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:.2f}{unit}"
    return str(n)


def _steps_for(planner: Any, samples: int, batch: int, partial: bool) -> int:
    """The fewest global steps from step 0 that deliver at least `samples` samples.

    Every step delivers `batch` samples but, under `Last.PARTIAL`, an epoch's last step, which
    delivers what is left of the epoch. Every epoch is the same number of samples and steps."""
    if not partial:
        return math.ceil(samples / batch)
    steps_e = int(planner.epoch_first_step(1)) - int(planner.epoch_first_step(0))
    per_epoch = (steps_e - 1) * batch + int(planner.valid(steps_e - 1))
    whole = (
        samples - 1
    ) // per_epoch  # (epochs passed whole; then the rest, 1 to per_epoch samples, in the next)
    return whole * steps_e + math.ceil((samples - whole * per_epoch) / batch)


def token_budget(pipe: Pipeline, tokens: int, epochs: int | None = None) -> TokenBudget:
    """`Pipeline.token_budget`: the steps that hold `tokens`, and each source's share of them.

    Raises:
        ValueError: The pipeline is not a token pipeline, or `tokens` or `epochs` is not
            positive."""
    from forebay import _forebay
    from forebay.options import Last

    tk = pipe._tokens
    if tk is None:
        raise ValueError("token_budget: a token pipeline (Tokens)")
    if int(tokens) < 1:
        raise ValueError("token_budget(tokens=): a positive number of tokens")
    if epochs is not None and int(epochs) < 1:
        raise ValueError(
            "token_budget(epochs=): a positive number of epochs, or None for steps without end"
        )
    p = pipe.plan
    args, kw = pipe._token_args()
    kw.pop("device", None)
    kw.pop("start_step", None)
    kw.update(dp_size=1, dp_rank=0)
    args = (args[0], p.global_batch_size, *args[2:])
    # (one rank holding the global batch: the whole plan's steps, on the pipeline's plan)
    planner = _forebay.TokenPlanner(*args, **kw, plan=pipe._shared_token_plan())
    # (at least `tokens`: the samples that hold them, then the steps that deliver those samples)
    steps = _steps_for(
        planner, math.ceil(int(tokens) / tk.seq_len), p.global_batch_size, p.last is Last.PARTIAL
    )
    shortfall = 0
    if epochs is not None and steps > int(planner.epoch_first_step(int(epochs))):
        steps = int(planner.epoch_first_step(int(epochs)))
        shortfall = int(tokens) - sum(planner.source_samples(steps)) * tk.seq_len
    samples = planner.source_samples(steps)
    per_pass = planner.sources()["windows"]
    supervision = planner.supervision() if tk.loss_mask else None
    names = pipe._token_source_names()
    total = sum(samples)
    epochs_made, e, at = 0.0, 0, 0
    while at < steps:  # (epochs can differ in steps: whole ones, then the share of the last)
        a, b = planner.epoch_first_step(e), planner.epoch_first_step(e + 1)
        n = b - a
        if n <= 0:
            break
        take = min(steps - at, n)
        epochs_made += take / n
        at += take
        e += 1
    out = []
    for i, n in enumerate(samples):
        passes = n / per_pass[i] if per_pass[i] else 0.0
        sup = None if supervision is None else round(passes * supervision[i][1])
        out.append(
            SourceBudget(
                names[i], int(n), int(n) * tk.seq_len, n / total if total else 0.0, passes, sup
            )
        )
    return TokenBudget(int(tokens), steps, epochs_made, tuple(out), max(shortfall, 0))
