# Speech recognition: Lhotse duration-budget batching

## What the canonical loader does
Lhotse, run directly in `reference.py`: `estimate_duration_buckets` (10 bins of equal total duration) and `DynamicBucketingSampler(max_duration=200, quadratic_duration=None or 30, shuffle=True, drop_last=False)`. Batches hold cuts of one bucket whose padded size (cuts x longest) reaches the budget.

## The forebay pipeline
```python
--8<-- "zoo/asr_lhotse/forebay_loader.py"
```

- [`Pipeline.audio`][forebay.Pipeline.audio] with `buckets=` (Lhotse's duration bins as edges, from a `duration` column) keeps each batch to one bucket.
- [`forebay.Budget(seconds=200, quadratic=..., flush_epochs=True)`][forebay.Budget] sizes batches by padded duration (clips x longest clip); `flush_epochs=True` emits an epoch's leftovers (`drop_last=False`). `Plan.batch` caps clips per batch (Lhotse's `max_cuts`).
- Batch sizes vary per step; `batch["audio"]` is `float32 [B, T]` zero-padded to the batch's longest clip with `batch["length"]`. Each rank takes its own batch of a step (`Plan(rank=...)`), deterministic and resumable.

## Checked against the canonical loader
`python zoo/asr_lhotse/check.py LIBRISPEECH_LANCE` (train-clean-100, 28,539 utterances).

| | Lhotse | forebay |
|---|---|---|
| batches / epoch (linear / quadratic 30) | 2,038 / 3,004 | 2,035 / 3,009 |
| batch size | mean 14.0 / 9.50 | 14.02 / 9.49 (KS 0.007 / 0.004) |
| padding overhead | 7.9% / 7.5% | 7.8% / 7.5% |
| batches per bucket (TV) | | 0.0035 / 0.0036 |
| padded size max | 223 / 312 s (0.8% of batches over 200) | 200 / 200 s |
| each utterance once per epoch | yes | yes |
| lane == plan view; 2 ranks disjoint, covering the epoch | | yes |

## Throughput
LibriSpeech 100 h, 16 kHz, 200 s budget batches. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md). `python zoo/asr_lhotse/bench.py LIBRISPEECH_LANCE LIBRISPEECH_DIR`.

| canonical (Lhotse DynamicBucketingSampler + collate_audio, 12 workers) | as-is | tuned |
|---|---|---|
| 1,030/s | 2,477/s (x2.4; FLAC decode) | 2,613/s (x2.5; data is 13 GB, larger than the page cache) |

FLAC decode on the CPU is the limit; [`tune`][forebay.tune] sweeps the audio lane's decode threads. PCM storage decodes about 10x cheaper at about 2x the bytes.

## Caveats
- Budget batching is on the audio lane only; image and video lanes use a fixed batch size.
- Lhotse can overshoot `max_duration` when a batch's last cut is its longest; forebay's budget is a hard ceiling (a fixed memory bound).
- Lhotse picks a random ready bucket from a 20k-cut buffer; forebay emits each bucket's batch when it fills in the shuffled stream. Statistics agree (table above), the order does not.
