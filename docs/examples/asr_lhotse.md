# Speech recognition: Lhotse duration-budget batching

## What the original loader does { #what-the-canonical-loader-does }
`reference.py` runs Lhotse directly. `estimate_duration_buckets` splits the cuts into 10 bins of equal total duration, and `DynamicBucketingSampler(max_duration=200, quadratic_duration=None or 30, shuffle=True, drop_last=False)` batches them. Each batch holds cuts from one bucket, and a batch is complete when its padded size (cuts x longest cut) reaches the budget.

## The Forebay pipeline
```python
--8<-- "zoo/asr_lhotse/forebay_loader.py"
```

- [`forebay.Audio`][forebay.Audio] reads whole rows under `Plan(units=forebay.Spans(max_seconds=30.0))`, and the budget keeps each batch to one duration bucket. The bucket edges are Lhotse's duration bins, read against a `duration` column.
- `Plan(batching=forebay.Budget(...))` sizes each batch by its padded duration (clips x longest clip), with a 200 s budget here, and takes Lhotse's quadratic duration setting too. With `Plan(last=forebay.Last.PARTIAL)` it emits each epoch's leftovers as partial batches, as Lhotse does with `drop_last=False`. The plan's batch size caps the number of clips per batch, like Lhotse's `max_cuts`.
- Batch sizes vary from step to step. `batch["audio"]` is a `float32 [B, T]` tensor, zero-padded to the batch's longest clip, and `batch["length"]` holds each clip's length. Each rank takes its own batch of a step, and the order is deterministic and resumable.

## Checked against the original loader { #checked-against-the-canonical-loader }
`python zoo/asr_lhotse/check.py LIBRISPEECH_LANCE` runs the check on train-clean-100 (28,539 utterances).

| | Lhotse | Forebay |
|---|---|---|
| batches / epoch (linear / quadratic 30) | 2,038 / 3,004 | 2,035 / 3,009 |
| batch size | mean 14.0 / 9.50 | 14.02 / 9.49 (KS 0.007 / 0.004) |
| padding overhead | 7.9% / 7.5% | 7.8% / 7.5% |
| batches per bucket (TV) | | 0.0035 / 0.0036 |
| padded size max | 223 / 312 s (0.8% of batches over 200) | 200 / 200 s |
| each utterance once per epoch | yes | yes |
| delivered == plan view; 2 ranks disjoint, covering the epoch | | yes |

KS and TV both measure how far apart two distributions are, and are 0 when they match. KS is the largest gap between the cumulative distributions, and TV the total variation distance.

## Throughput

The workload is LibriSpeech 100 h at 16 kHz in 200 s budget batches.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

To reproduce the workload, run `python zoo/asr_lhotse/bench.py LIBRISPEECH_LANCE LIBRISPEECH_DIR`.

<!-- zoo:rates -->

=== "A100"

    No measurement is available for this machine.

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (12 workers) | 1,092/s | 0.60× | 0.72 GiB | 0.04 GiB | 0.54 s |
    | Optimised PyTorch (21 workers) | 1,816/s | 1.00× | 0.60 GiB | 0.04 GiB | 0.80 s |
    | Forebay default | 2,431/s | 1.34× | 0.12 GiB | 0.09 GiB | 0.08 s |
    | Forebay tuned | 3,165/s | 1.74× | 0.12 GiB | 0.09 GiB | 0.08 s |

<!-- /zoo:rates -->

## Caveats
- Budget batching works on `forebay.Audio` only. Images and video use a fixed batch size.
- Lhotse can overshoot `max_duration` when the last clip is the longest. Forebay starts a new batch before adding that clip. A clip longer than the [budget](../guides/audio.md#budget-batching) gets a batch of its own. Here the 30-second clip limit keeps every clip within the 200-second budget.
- Lhotse picks a random ready bucket from a buffer of 20k cuts. Forebay emits each bucket's batch as soon as it fills in the shuffled stream. The statistics agree (see the table above), but the order does not.

## Upstream
[lhotse-speech/lhotse](https://github.com/lhotse-speech/lhotse/tree/d72ceb0ed13ef61e9bccef8daba6992688387e4c) at commit `d72ceb0ed13ef61e9bccef8daba6992688387e4c` (v1.33.0, installed).

- The "upstream default" row runs Lhotse's sampler and audio collate, imported.
- Upstream's own machine settings: none (the `DataLoader` is the user's). The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| sampler | [`lhotse/dataset/sampling/dynamic_bucketing.py`, line 40](https://github.com/lhotse-speech/lhotse/blob/d72ceb0ed13ef61e9bccef8daba6992688387e4c/lhotse/dataset/sampling/dynamic_bucketing.py#L40-L429) |
| duration bins | [`lhotse/dataset/sampling/dynamic_bucketing.py`, line 432](https://github.com/lhotse-speech/lhotse/blob/d72ceb0ed13ef61e9bccef8daba6992688387e4c/lhotse/dataset/sampling/dynamic_bucketing.py#L432-L473) |
| audio collate | [`lhotse/dataset/collation.py`, line 148](https://github.com/lhotse-speech/lhotse/blob/d72ceb0ed13ef61e9bccef8daba6992688387e4c/lhotse/dataset/collation.py#L148-L250) |
| audio backend choice | [`lhotse/audio/backend.py`, line 119](https://github.com/lhotse-speech/lhotse/blob/d72ceb0ed13ef61e9bccef8daba6992688387e4c/lhotse/audio/backend.py#L119-L193) |

Where our loader differs from upstream's:

- the duration bins are estimated once, not at every epoch
- audio is read by the backend Lhotse picks for the installed libraries
