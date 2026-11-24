# Querying the plan, and the IO-free ceiling

Ask forebay what a pipeline will read, and how fast it can go, before or during training. The
plan view needs no IO and no GPU; it is the same plan, index and row selection the image lane runs
(bench/plan/check_plan_view.py checks that every step's rows and labels match what is delivered).

```python
pipe = (fb.Pipeline(fb.Plan(fb.Dataset("s3://bucket/imagenet"), batch=128, shuffle="global"))
        .image(size=224).to_torch("cuda:0").map(normalise))

view = pipe.plan_view(steps=500)          # PlanView: numpy columns
view.samples                              # per image / clip: step, slot, position, epoch, unit, row, rows, label, bytes
view.steps                                # per step: step, group, samples, reads, bytes, gets, fetched
view.summary()                            # labels per batch, label entropy, bytes quantiles, GETs/sample, MB/GET
samples, steps = view.to_pandas()         # for plotting

pipe.plan_view(shuffle="runs:64").summary()   # compare another plan without changing the pipeline

pipe.ceiling(train_step)                  # IO-free limit: one cached batch, .map + your step, repeated
view = pipe.plan_view()                   # now carries the ceiling
view.estimate()                           # per-step io_ms / decode_ms / bound_ms, samples_per_s, binding stage
view.estimate(latency_ms=60, concurrency=32, decode_ms_per_sample=0.4, decode_threads=10)

for _ in pipe: ...                        # train a while, then
pipe.explain()                            # loader rate vs ceiling; gains capped at the ceiling
```

`estimate()` is a pipelined model: each step costs the slowest of
- IO: its GETs over `concurrency` streams paying `latency_ms`, plus its fetched bytes at `bandwidth_gbps`;
- decode: its samples x `decode_ms_per_sample` / `decode_threads` (optional);
- training: `step_ms`, by default the measured `ceiling()`.

Defaults: object storage 25 ms, 1 GB/s, 64 streams; local files 0.1 ms, 3 GB/s, 16 streams.
`stage_samples_per_s` gives each stage's own rate, so a plot can show where speeding a stage stops
paying.

Checked on an RTX 2060 SUPER with ImageNet val from S3 (rustfs + 20 ms), ResNet-18 at 128 px, batch 128:

| plan | ceiling | estimate | measured |
|---|---|---|---|
| global shuffle | 4,134 | 2,223 (IO-bound) | 2,335 |
| runs:64 | 4,124 | 4,124 (training-bound) | 3,951 |

GETs: a merged read can serve several steps of a merge group (block shuffles merge across
batches). Each step carries its share, split by the bytes the read serves it, so the per-step `gets`
values are fractional and sum to the real request count.

Not yet covered: audio and video pipelines (plan_view raises), and the decode-cost model has no
default (pass `decode_ms_per_sample`; explain() reports the measured cost per image).
