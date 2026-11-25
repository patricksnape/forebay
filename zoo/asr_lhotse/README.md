# ASR duration-budget batching: Lhotse DynamicBucketingSampler

Canonical (Lhotse, run directly in reference.py): estimate_duration_buckets (10 bins, equal total
duration), DynamicBucketingSampler(max_duration=200, quadratic_duration None / 30, shuffle,
drop_last False): batches of one bucket whose padded size (cuts x longest) reaches the budget.

forebay: `.audio(buckets=Lhotse's bins, budget=fb.Budget(seconds=200, quadratic=..., padded=True,
flush_epochs=True))`, Plan.batch = max cuts per batch. New: the planner's budget batching
(forebay-plan budget.rs) and the audio lane's variable batch size (it already padded to the batch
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
| lane == plan_view; 2 ranks disjoint, covering the epoch | | yes |

Gaps:
- FIXED (gap A, audio): variable batch sizes by a cost budget: padded (Lhotse) or summed, per-bucket
  budgets, quadratic cost, epoch-end flush (kohya-style partial batches), per-rank batches,
  deterministic resume (budget_cursor_at). Not yet on the image / video lanes (fixed B there).
- Difference by design: Lhotse can overshoot max_duration when a batch's last cut is its longest;
  forebay's budget is a hard ceiling (a fixed memory bound).
- Different (equal statistics): Lhotse picks a random ready bucket from a 20k-cut buffer;
  forebay emits each bucket's batch when it fills in the shuffled stream.
