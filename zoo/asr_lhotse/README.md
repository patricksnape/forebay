# ASR duration-budget batching: Lhotse DynamicBucketingSampler

## Original loader

`reference.py` runs Lhotse directly: estimate_duration_buckets (10 bins, equal total
duration), DynamicBucketingSampler(max_duration=200, quadratic_duration None / 30, shuffle,
drop_last False): batches of one bucket whose padded size (cuts x longest) reaches the budget.

## Forebay pipeline

`forebay.Plan(units=forebay.Spans(max_seconds=30), batching=forebay.Budget(seconds=200,
buckets=Lhotse's bins, quadratic=..., padded=True), last=forebay.Last.PARTIAL)` with `forebay.Audio(rate=16000)`,
Plan.global_batch_size = max cuts per batch.

## Check

`python zoo/asr_lhotse/check.py LIBRISPEECH_LANCE`, train-clean-100, 28,539 utterances:

| | Lhotse | Forebay |
|---|---|---|
| batches / epoch (linear / quadratic 30) | 2,038 / 3,004 | 2,035 / 3,009 |
| batch size (KS) | mean 14.0 / 9.50 | 14.02 / 9.49 (KS 0.007 / 0.004) |
| padding overhead | 7.9% / 7.5% | 7.8% / 7.5% |
| batches per bucket (TV) | | 0.0035 / 0.0036 |
| padded size max | 223 / 312 s (0.8% of batches over 200) | 200 / 200 s |
| each utterance once per epoch | yes | yes |
| engine == plan.view(); 2 ranks disjoint, covering the epoch | | yes |

## Throughput

`python zoo/asr_lhotse/bench.py LIBRISPEECH_LANCE LIBRISPEECH_DIR` compares Lhotse's own stack (prepare_librispeech,
DynamicBucketingSampler, collate_audio in a DataLoader) with Forebay. `forebay.tune` sweeps the audio decode threads.
[Performance](../../docs/performance/index.md) has the results.

## Differences

- Lhotse can exceed `max_duration` when the last clip is the longest. Forebay starts a new batch before adding that
  clip. A clip longer than the budget gets its own batch. Here every clip fits within the 200-second budget.
- Lhotse picks a random ready bucket from a 20k-cut buffer; Forebay emits each bucket's batch when it fills in the
  shuffled stream. The statistics are equal, the order is not.
- Budget batching works on `forebay.Audio` only.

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
