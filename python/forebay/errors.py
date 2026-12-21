"""The exceptions a pipeline raises about its data, and what they say of each failed sample.

```python
try:
    for step, batch in pipe.epoch(0):
        train(batch)
except forebay.errors.TooManyFailures as e:
    for s in e.samples:
        print(s.row, s.path, s.reason)
    raise
```

Every one is a [`DataError`][forebay.errors.DataError], which is a `RuntimeError`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from forebay.options import Option

#: Failed samples a message lists; the exception's `samples` holds them all.
LISTED = 5


class Stage(Option):
    """Where a sample failed (`FailedSample.stage`)."""

    READ = "read"
    """Its bytes could not be read."""
    DECODE = "decode"
    """Its bytes could not be decoded, or your own `Python` function raised an error."""


@dataclass(frozen=True)
class FailedSample:
    """A sample that could not be read or decoded.

    Attributes:
        step: The step it was planned for.
        row: Its dataset row.
        source: The batch key of the source that failed, such as `"image"`.
        stage: Whether reading or decoding failed.
        reason: What went wrong.
        path: The path or URL of the file that holds the sample. `None` when it is not known."""

    step: int
    row: int
    source: str
    stage: Stage
    reason: str
    path: str | None = None

    def __str__(self) -> str:
        """The sample, its file and the reason, on one line."""
        at = f" ({self.path})" if self.path is not None else ""
        return f"row {self.row}, {self.source!r}{at}: {self.stage.value} failed: {self.reason}"


def listing(samples: Sequence[FailedSample]) -> str:
    """Return the lines a message ends with: the first samples, one per line, and how many more.

    Args:
        samples: The failed samples."""
    lines = [f"\n  {s}" for s in samples[:LISTED]]
    if len(samples) > LISTED:
        lines.append(f"\n  and {len(samples) - LISTED} more")
    return "".join(lines)


class DataError(RuntimeError):
    """The base class of the errors a pipeline raises about its data.

    Attributes:
        samples: The failed samples behind the error, oldest first. At most the newest 1,024 of a
            run are kept."""

    def __init__(self, message: str, samples: Sequence[FailedSample] = ()) -> None:
        self.message = message
        self.samples = list(samples)
        super().__init__(message + listing(self.samples))

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle by the arguments, so the error crosses process boundaries whole."""
        return type(self), (self.message, self.samples)


class StepFailed(DataError):
    """Raised when every sample of a step failed, so that none is left to replace them.

    `to_torch(on_failure=forebay.OnFailure.REPLACE_OR_ZERO)` delivers such a step instead, with its
    samples set to zero.

    Attributes:
        step: The step.
        samples: Its failed samples."""

    def __init__(self, message: str, samples: Sequence[FailedSample] = (), step: int = -1) -> None:
        self.step = step
        super().__init__(message, samples)

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle by the arguments."""
        return type(self), (self.message, self.samples, self.step)


class TooManyFailures(DataError):
    """Raised when more samples failed than `max_failures` or `max_failure_rate` allows.

    Attributes:
        failed: How many samples failed so far.
        delivered: How many samples were delivered so far.
        samples: The failed samples."""

    def __init__(
        self,
        message: str,
        samples: Sequence[FailedSample] = (),
        failed: int = 0,
        delivered: int = 0,
    ) -> None:
        self.failed, self.delivered = failed, delivered
        super().__init__(message, samples)

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle by the arguments."""
        return type(self), (self.message, self.samples, self.failed, self.delivered)


class ReadFailed(DataError):
    """Raised when the reads keep failing and the loop stops, as when a store is unreachable."""
