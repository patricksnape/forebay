# Speech recognition: Lhotse duration-budget batching

## What the canonical loader does
`reference.py` runs Lhotse directly. `estimate_duration_buckets` splits the cuts into 10 bins of equal total duration, and `DynamicBucketingSampler(max_duration=200, quadratic_duration=None or 30, shuffle=True, drop_last=False)` batches them. Each batch holds cuts from one bucket, and a batch is complete when its padded size (cuts x longest cut) reaches the budget.

## The forebay pipeline
```python
--8<-- "zoo/asr_lhotse/forebay_loader.py"
```

- [`Pipeline.audio`][forebay.Pipeline.audio] keeps each batch to one duration bucket. The bucket edges are Lhotse's duration bins, read against a `duration` column.
- [`forebay.Budget`][forebay.Budget] sizes each batch by its padded duration (clips x longest clip), with a 200 s budget here, and takes Lhotse's quadratic duration setting too. It emits each epoch's leftovers as partial batches, as Lhotse does with `drop_last=False`. The plan's batch size caps the number of clips per batch, like Lhotse's `max_cuts`.
- Batch sizes vary from step to step. `batch["audio"]` is a `float32 [B, T]` tensor, zero-padded to the batch's longest clip, and `batch["length"]` holds each clip's length. Each rank takes its own batch of a step, and the order is deterministic and resumable.

## Checked against the canonical loader
`python zoo/asr_lhotse/check.py LIBRISPEECH_LANCE` runs the check on train-clean-100 (28,539 utterances).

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
The workload is LibriSpeech 100 h at 16 kHz in 200 s budget batches. Figures are samples/s in steady state, the median of alternating runs, on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method. To reproduce, run `python zoo/asr_lhotse/bench.py LIBRISPEECH_LANCE LIBRISPEECH_DIR`.

| canonical (Lhotse DynamicBucketingSampler + collate_audio, 12 workers) | as-is | tuned |
|---|---|---|
| 1,030/s | 2,477/s (x2.4; FLAC decode) | 2,613/s (x2.5; data is 13 GB, larger than the page cache) |

FLAC decode on the CPU is the limit, and [`tune`][forebay.tune] sweeps the audio lane's decode threads. PCM storage decodes about 10x more cheaply but takes about 2x the bytes.

## Caveats
- Budget batching works on the audio lane only. Image and video lanes use a fixed batch size.
- Lhotse can overshoot `max_duration` when a batch's last cut is its longest. forebay's budget is a hard ceiling, which gives a fixed memory bound.
- Lhotse picks a random ready bucket from a buffer of 20k cuts. forebay emits each bucket's batch as soon as it fills in the shuffled stream. The statistics agree (see the table above), but the order does not.
