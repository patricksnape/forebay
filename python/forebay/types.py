"""Types for annotating your own code: what forebay's calls return, and the base of the batch rules.

```python
def save(state: forebay.types.ResumeState) -> None: ...
```
"""

from __future__ import annotations

from typing import TypedDict

from forebay._resume import ResumeState
from forebay.capabilities import Capabilities, Gpu
from forebay.spec import Rule

__all__ = ["Capabilities", "Gpu", "PipelineStats", "ResumeState", "Rule"]


class PipelineStats(TypedDict, total=False):
    """What the iteration delivered so far, as `Pipeline.stats()` returns (empty before a batch).

    Attributes:
        steps: Steps delivered.
        samples: Samples delivered.
        samples_per_s: Delivery rate.
        wait_ms_mean: Mean time the consumer waited for a batch over the run, in ms.
        wait_ms_p50: Median of that wait after the first batch, in ms, to within 5%.
        wait_ms_p95: Its 95th percentile.
        wait_ms_p99: Its 99th percentile.
        step_ms_p50: Median time from one batch to the next, in ms, to within 5%.
        step_ms_p95: Its 95th percentile.
        io: Per engine, the IO scheduler summary."""

    steps: int
    samples: int
    samples_per_s: float
    wait_ms_mean: float
    wait_ms_p50: float
    wait_ms_p95: float
    wait_ms_p99: float
    step_ms_p50: float
    step_ms_p95: float
    io: list[str]
