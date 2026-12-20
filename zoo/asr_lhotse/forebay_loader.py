"""Lhotse's duration-budget batching for speech, loaded with forebay.

The audio engine uses Lhotse's duration bins as its bucket edges, and a
`forebay.Budget` fills each batch up to `max_duration` seconds of padded audio
(clips x the longest clip). Each epoch's leftovers are emitted as partial
batches, as Lhotse does with `drop_last=False`. The plan's batch size caps the
clips per batch, like Lhotse's `max_cuts`.
"""

from collections.abc import Sequence

import forebay


def pipeline(
    uri: str,
    edges: Sequence[float],
    max_duration: float = 200.0,
    quadratic: float | None = None,
    max_cuts: int = 256,
    seed: int = 0,
    world_size: int = 1,
    rank: int = 0,
) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(uri),
        global_batch_size=max_cuts,
        seed=seed,
        world_size=world_size,
        rank=rank,
        units=forebay.Spans(max_seconds=30.0),
        batching=forebay.Budget(
            seconds=max_duration, buckets=edges, quadratic=quadratic
        ),
        last=forebay.Last.PARTIAL,
    )
    return forebay.Pipeline(plan, forebay.Audio(rate=16000))
