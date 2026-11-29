"""forebay: the audio lane with Lhotse's duration bins as bucket edges and Budget(max_duration,
quadratic=..., padded=True: clips x the longest <= max_duration), flush_epochs (drop_last False:
an epoch's leftovers are emitted). Plan.batch caps clips per batch (Lhotse max_cuts)."""
import forebay


def pipeline(uri, edges, max_duration=200.0, quadratic=None, max_cuts=256, seed=0, dp=(1, 0)):
    return (forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), batch=max_cuts, seed=seed, rank=dp))
            .audio(rate=16000, max_seconds=30.0, buckets=edges,
                   budget=forebay.Budget(seconds=max_duration, quadratic=quadratic, flush_epochs=True)))
