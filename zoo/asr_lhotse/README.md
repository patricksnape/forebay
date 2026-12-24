# ASR duration-budget batching: Lhotse DynamicBucketingSampler

Canonical (Lhotse, run directly in reference.py): estimate_duration_buckets (10 bins, equal total
duration), DynamicBucketingSampler(max_duration=200, quadratic_duration None / 30, shuffle,
drop_last False): batches of one bucket whose padded size (cuts x longest) reaches the budget.

forebay: `forebay.Plan(units=forebay.Spans(max_seconds=30), batching=forebay.Budget(seconds=200,
buckets=Lhotse's bins, quadratic=..., padded=True), last=forebay.Last.PARTIAL)` with `forebay.Audio(rate=16000)`,
Plan.global_batch_size = max cuts per batch. New: the planner's budget batching
(forebay-plan budget.rs) and the audio engine's variable batch size (it already padded to the batch
maximum).

Check (`python zoo/asr_lhotse/check.py LIBRISPEECH_LANCE`, train-clean-100, 28,539 utterances):
| | Lhotse | forebay |
|---|---|---|
| batches / epoch (linear / quadratic 30) | 2,038 / 3,004 | 2,035 / 3,009 |
| batch size (KS) | mean 14.0 / 9.50 | 14.02 / 9.49 (KS 0.007 / 0.004) |
| padding overhead | 7.9% / 7.5% | 7.8% / 7.5% |
| batches per bucket (TV) | | 0.0035 / 0.0036 |
| padded size max | 223 / 312 s (0.8% of batches over 200) | 200 / 200 s |
| each utterance once per epoch | yes | yes |
| engine == plan.view(); 2 ranks disjoint, covering the epoch | | yes |

Gaps:
- FIXED (gap A, audio): variable batch sizes by a cost budget: padded (Lhotse) or summed, per-bucket
  budgets, quadratic cost, epoch-end flush (kohya-style partial batches), per-rank batches,
  deterministic resume (budget_cursor_at). Not yet on the image / video engines (fixed B there).
- Lhotse can exceed `max_duration` when the last clip is the longest. Forebay starts a new
  batch before adding that clip. A clip longer than the budget gets its own batch. Here every
  clip fits within the 200-second budget.
- Different (equal statistics): Lhotse picks a random ready bucket from a 20k-cut buffer;
  forebay emits each bucket's batch when it fills in the shuffled stream.

Bench (`python zoo/asr_lhotse/bench.py LIBRISPEECH_LANCE LIBRISPEECH_DIR`): Lhotse's own stack
(prepare_librispeech, DynamicBucketingSampler, collate_audio in a DataLoader) vs forebay.
- FIXED (found by the bench): the audio engine staged every batch as B x max_seconds (256 x 30 s =
  491 MB pinned per region, the device pool likewise): +3.0 GB RAM, +0.9 GB VRAM, 1.7 s to the first
  batch. Clips are now packed by their planned lengths and a budget sizes the staging (200 s: 13 MB):
  +0.4 GB / +0.0 GB / 0.17 s, and 1,713 -> 2,393 /s.
- forebay.tune sweeps the audio engine's decode threads.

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
