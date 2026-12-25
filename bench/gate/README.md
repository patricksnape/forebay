# Benchmark gate

`paired.py` checks that a change does not slow forebay down. Every check compares against one fixed baseline
build, never only against the previous change, so small losses cannot add up from change to change. The baseline
is measured once, carefully, and stored. Each change then runs a short check against the stored numbers, and only
a borderline or failing check escalates to a long paired run.

Each build to compare is a virtual environment with that forebay installed. The commands below use
`$FROZEN` for the baseline's interpreter and `$CANDIDATE` for the build under test. Every measurement runs in a
fresh process, one at a time, on a machine with nothing else running.

## Make the data

```sh
python bench/gate/paired.py data
```

`data` writes the synthetic datasets (the same bytes on every run) to `--data`, indexes the image folder in place,
and skips each dataset that exists. The `video` dataset needs `ffmpeg` with libx264. The `zarr` and `vlm` datasets
need `zarr` and `transformers` in the interpreter that runs `data`. The token workloads read the corpora that
`bench/tokens/corpus.py` makes.

## Make the reference

```sh
python bench/gate/paired.py reference --python $FROZEN --out bench-ref/2723510 --label 2723510
```

Per workload, `reference` makes one discarded warm run, then `--runs` runs (15 by default), each 20 seconds of
delivery after a warm-up. It writes:

- `runs.jsonl`: every run's measures;
- `summary.json`: per workload the median throughput, a bootstrap 95% interval of that median, the run-to-run
  coefficient of variation (CV), and the medians of the other measures; the machine's fingerprint (GPU and driver,
  kernel, CPU model and governor, memory, the CPUs the runs use); the build's identity (a hash of its installed package); and the
  harness's identity (a hash of the measurement code, and a hash of each workload's pipeline).

A reference of the default workloads is 34 workloads × 16 runs of about half a minute each. A rerun into the same
directory completes the workloads that have fewer runs, so an interrupted sweep resumes, and `--workloads` adds a
workload to an existing reference. A rerun refuses a directory that was measured on another machine, build or
harness.

Every measured run (`reference`, `check` and `run`) is confined to the CPUs that share CPU 0's last-level cache:
CPUs 0-2 and 6-8 of a Ryzen 5 3600, one of its two core complexes. Spread over both caches, the host-bound
workloads move with where their threads land: on that machine tensor-raw ranged 88,700 to 111,000 samples/s over
8 runs on every CPU, and 128,600 to 130,200 confined to one cache.

Make the reference again when `check` reports DRIFT, after a driver, kernel or BIOS change, or after a change to
the harness or a workload's pipeline.

## Check a change

```sh
python bench/gate/paired.py check --reference bench-ref/2723510 --candidate $CANDIDATE --workloads tensor-raw npy
```

For each workload, `check` makes one discarded warm run of the candidate. It then makes `--runs` candidate runs
(5 by default) with `--drift-runs` fresh runs of the baseline (2 by default) spread among them. `--out DIR` keeps
the runs (`runs.jsonl`) and the verdicts (`check.json`).

| Verdict | Condition | What to do |
|---|---|---|
| `pass` | ratio ≥ 0.98 and its interval's lower bound ≥ 0.98 | nothing |
| `pass?` | ratio ≥ 0.98, lower bound < 0.98 | escalate to a paired run |
| `FAIL` | ratio < 0.98 | escalate to a paired run, then fix the loss |
| `DRIFT` | the fresh baseline median is further from the stored median than the drift tolerance, or the workload's pipeline changed | make the reference again on a quiet machine |

The drift tolerance follows each workload's stored noise, so a noisy workload does not refuse a verdict by chance
while a quiet one stays at 2%:

```
tolerance = max(0.02, 2.576 * sqrt(pi / 2) * CV * sqrt(1 / drift_runs + 1 / reference_runs))
```

`CV` is the stored runs' coefficient of variation, `sqrt(pi / 2)` turns the standard error of a mean into that of a
median, and 2.576 is the two-sided 99% normal quantile: a baseline that has not moved exceeds the noise term in
about one check in 100. With 15 reference runs and 2 drift runs, the tolerance stays at 2% up to a CV of about
0.8%, and is 7% at a CV of 3%. `check` prints each workload's tolerance beside its drift.

The ratio is the candidate's median throughput over the stored median. Its 95% interval is a bootstrap that
resamples both the candidate's runs and the stored runs. Before running anything, `check` refuses with DRIFT
when the machine's fingerprint, the baseline build or the measurement code differs from the reference's.

Under the verdicts, `check` prints the stored and the candidate's medians of the other measures: time to the
first batch, p95 and p99 wait in `next()`, CPU time per sample, peak device and pinned host memory, and bytes read
per delivered sample. It marks a measure `WORSE` when it rose by more than 10% and by more than a small absolute
amount (`MEASURES` in `paired.py`). A `WORSE` measure beside a `pass` still needs a look: a change may hold its
throughput while costing CPU or memory.

The exit status is 3 on any DRIFT, else 1 on any FAIL, else 2 on any `pass?`, else 0.

### Which workloads to check

Check every workload that runs code the change touches, including the code's transitive consumers (the table
below). Before a milestone ends, and before deleting old code, check every workload.

## Escalate to a paired run

On `pass?` or `FAIL`, `check` prints the exact command of a paired run of those workloads, 20 pairs each:

```sh
python bench/gate/paired.py run --baseline $FROZEN --candidate $CANDIDATE --pairs 20 --seconds 20 \
    --out OUT --workloads npy
python bench/gate/paired.py report OUT
```

`run` alternates the two builds and reports the ratio from the paired log-ratios with t and bootstrap
intervals. The paired run decides: it passes when its ratio is at least 0.98. A `pass?` that stays a `pass?` at
20 pairs is unresolved when other measures got worse; find the cause before merging. Runs of the same builds in
several directories pool with `report OUT MORE ...`.

## Find where a regression is

A paired run says that a workload got slower; `trace` says which stage did. It runs each workload once per build
under `forebay.trace`, each in a fresh process with `run`'s warm-up and `--seconds`, and adds up the spans of the
timed window per span name and thread kind:

```sh
python bench/gate/paired.py trace --baseline $BASELINE --candidate $CANDIDATE --seconds 10 \
    --out OUT --workloads image-tensor [--perf-stat] [--baseline-harness OLD/paired.py]
```

Per workload it prints one row per span and thread kind found in both builds: the time per delivered sample in
each build, its change and ratio, and the spans per delivered batch, sorted by the change (the largest increase
first). Spans found in one build only follow, marked as such: a build older than a span has none. `OUT/trace.json`
keeps the figures, `OUT/trace.txt` the table, and `OUT/<baseline|candidate>/<workload>.trace.json` each run's
timeline, which ui.perfetto.dev opens.

Read the table with these in mind:

- The time is the spans' total over the window divided by the delivered samples. A stage on several threads (the
  decode threads) can take more time per sample than the batch took to arrive.
- Spans nest: `python.wait` holds everything the consumer waited for (`join.wait`, `image.wait`, ...), and
  `join.wait` holds the wait for each source's part. Look for the innermost span that changed.
- The thread kind is the thread's name without its number (`forebay-decode`). Threads Rust did not name, the
  consumer's and Python's own, are `python`.
- The recorder keeps `--max-events` spans (2,000,000 by default). When it drops spans over the cap, the figures
  cover the batches delivered until the last recorded span, and the table says so.
- Tracing costs time in both builds; compare the two traced rates, not a traced rate with a `run`.

`--perf-stat` also runs each build once under `perf stat`, untraced, and counts instructions, cycles, branches and
branch misses of the delivery loop alone (perf stat's control FIFOs start and stop the count around it), per
delivered sample. Instructions per sample separate more work from slower work: more instructions is a change in
the code's path, the same instructions in more cycles is memory, cache or contention. Without `perf` installed the
option is skipped with a note; with `kernel.perf_event_paranoid` at 2 (the default) perf counts user space only,
and the table says so.

`run` and `trace` take `--baseline-harness`: another copy of `paired.py` whose workloads the baseline build runs.
A build from before an API change cannot run this file's workloads, so give it the `paired.py` of its own commit;
the measurement code is still this file's, the same for both builds. A build from before a change of the manifest
format cannot read datasets indexed after it: `--baseline-data`, `--baseline-tokens` and `--baseline-tokens-small`
give the baseline its own copies (each defaults to the candidate's).

### Profile a commit

To bisect, build each commit as the shipped wheel is built: `maturin build` in `python/`, with no `--release`
(`[tool.maturin] profile = "wheel"` in `python/pyproject.toml`: fat LTO and one codegen unit; `--release` builds
the release profile, whose different inlining moves small workloads by 2 to 4% on a Ryzen 5 3600 with an RTX
2060 SUPER). Each build needs a target directory and a virtual environment of its own:

```sh
cd python && CARGO_TARGET_DIR=../target-bisect maturin build -o ../wheels-bisect -i $VENV/bin/python
uv pip install --python $VENV/bin/python --force-reinstall --no-deps ../wheels-bisect/forebay-*.whl
```

The wheel profile keeps line-level debug information in forebay's own crates (the release profile's `debug = 1`;
the dependencies have none), so `perf record` and `perf report` name forebay's functions and their source lines in
a locally built wheel:

```sh
perf record -e cycles:u -g --user-callchains -o perf.data -- \
    $VENV/bin/python bench/gate/paired.py one image-tensor --seconds 10
perf report -i perf.data --no-children --sort dso,symbol
perf report -i perf.data --no-children -g none --sort symbol,srcline --dsos _forebay.abi3.so
```

`cycles:u` and `--user-callchains` keep to user space, which is all an unprivileged user may sample while
`kernel.perf_event_paranoid` is 2 (the default). Released wheels are stripped, so profile a local build.

## Check that a change delivers the same samples

`schedules.py` records what a build delivers, step by step, so that a later build can be checked against it
before its speed is compared. Speed is only comparable between builds that deliver the same samples.

```sh
$FROZEN bench/gate/schedules.py capture --out SCHED/old --manifests SCHED/manifests-old
$CANDIDATE bench/gate/schedules.py capture --out SCHED/new
python bench/gate/schedules.py compare SCHED/old SCHED/new
```

`capture` runs each *case* in a fresh process of the interpreter that runs it. `--jobs N` runs N cases at a time; a
case that fails beside others is run again alone (it may only have run out of GPU memory), and the datasets cases
share are made once under a lock; `--durations EARLIER` starts the cases that took longest there first. `schedules.py
list` names the cases, in four groups:

- `gate-*`: every workload above, on its gate data;
- `conformance-*-cpu`, `conformance-*-cuda`: each executor of `python/tests/test_conformance.py`, on its small
  datasets (made once under `--fixtures`);
- `probe-*`: a windowed join of an image and a tensor; packed documents of 6, 6, 4 and 4 tokens with seeds 0 and 1
  over three epochs (each sample's `source_epoch`); 12 short audio clips under a duration budget over four epochs,
  on one rank and on each of two ranks; and a state saved on one rank and loaded on two, whose halves of each step
  must join into the straight run's step, pixels included;
- `zoo-*`: each zoo entry's pipeline as its `bench.py` measures it as-is, when its data is under `--zoo`
  (`zoo/entries.py`); a case whose data is missing, or whose index the build cannot read, is skipped and
  named.

Per case, `DIR/<case>.jsonl` holds a header (the build, a hash of the case's definition, each epoch's first and
end step, the rows `Plan.view` plans for the first steps, and the identity of the data), one line per delivered
step and a footer. Each case records the first 8 steps (`--steps`) of epochs 0 and 1, or every step of the epochs
it names when they are short. It then builds the pipeline again, loads the state saved halfway through epoch 0 and
records the rest of those steps. A step's line describes every batch entry: its type, dtype, shape and device, a
SHA-256 of its bytes, and its values (`row`, `position`, `epoch` and `draw` at any size, other integer entries such
as offsets up to 4,096 elements) or summary statistics (decoded media and floating-point entries). The footer says whether the
resumed steps equal the straight ones and whether the delivered rows equal the planned ones.

An entry is *exact* unless it holds floating-point values or decoded media (`TOLERANT` in `schedules.py`: images,
video, audio and heatmaps). `compare` requires the same steps, entries, dtypes and shapes, the same digest of every
exact entry, and, for a tolerant entry whose digest differs, statistics within `--rtol` and `--atol`. It prints
each case's first differences, and exits with 1 when a case differs and 2 when a case is missing from the new
capture.

`DIR/digest.json` holds each case's *schedule* digest (its exact entries and epoch bounds) and *fixture* digest (its
data's identity), and one digest of each kind over every case. Two builds that deliver the same samples from the
same data have the same digests. A dataset indexed again changes the fixture digest but not the schedule digest.
`--manifests DIR` keeps a copy of the manifest directory (`_forebay`) of each local dataset a case reads, so the
indexes a capture came from survive a new index of the data.

## Workloads

| Workload | Pipeline |
|---|---|
| `tokens` | `forebay.TokenWindows(2048)` read by `forebay.Tokens()`, global shuffle, host |
| `tokens-packed` | `forebay.TokenWindows(1023, packing=forebay.DocumentPacking())`, host |
| `tensor-raw`, `tensor-fbzc` | `forebay.Tensor` of float16 (4, 64, 64), raw and `forebay.Codec.FBZC`, GPU |
| `tensor-cpu` | `tensor-fbzc` on a CPU pipeline (`to_numpy()`) |
| `tensor-offsets` | `tensor-raw`'s latents with `forebay.Fields(rows=forebay.RowOffsets(...))`: 16 future rows of a (7,) action, episodes of 128 rows |
| `tensor-replace` | `forebay.Tensor` of one file per row, every 100th file too short, replaced whole |
| `fields` | `forebay.Fields` alone: four scalar columns, host |
| `fields-lists` | `forebay.Fields` alone: a scalar and a list column, host |
| `tensor-lists` | `forebay.Tensor` with a scalar and a list field placed by the tensor lane, GPU |
| `image` | `forebay.Image()` with `RandomResizedCrop`, `HFlip` (in the decoder) and `Normalize` (the augment stage), GPU |
| `image-fields` | `image` with three dataset fields |
| `image-tensor` | the join of an image lane and a tensor lane over one plan |
| `image-window` | `image` under `forebay.StorageWindow(reuse=4)` with a 256 MiB GPU decoded pool |
| `image-rule` | `image-window` over the labelled table with `forebay.PerBatch("label", k=16)` |
| `image-augment` | `image` with `ColorJitter`, `GaussianBlur`, `Normalize` and `RandomErasing` |
| `image-geometric` | `Resize`, then `RandomScale`, `RandomCrop` and `HFlip` moving the image and a `forebay.Role.POINTS` tensor |
| `image-kernel` | `Resize` and `CenterCrop`, then a user `forebay.kernel.Kernel` (`gate_kernels.py`) |
| `image-pack` | `image` from a local `forebay.Pack` |
| `image-cpu` | `image` on a CPU pipeline (`to_numpy()`) |
| `image-replace` | `image` over the labelled table with every 100th JPEG corrupt (the failed ones replaced whole); not in the default list (`NEW` in `paired.py`: the baseline build fails it or never returns: measure it on the candidate alone with `one`) |
| `audio-budget` | `forebay.Audio` under `forebay.Spans(max_seconds=8.0)` with `forebay.Budget(seconds=60, buckets=(2, 4, 6))` and `forebay.Last.PARTIAL` |
| `audio-replace` | `audio-budget` with every 50th clip undecodable, replaced whole; failed steps delivered |
| `audio-cpu` | `audio-budget` on a CPU pipeline |
| `patches` | `forebay.Patches((64, 64, 64), per_row=4, at=forebay.Foreground("label", fraction=0.5))` of int16 volumes |
| `patches-replace` | `patches` with every 8th volume failing (injected), replaced whole |
| `patches-cpu` | `patches` on a CPU pipeline |
| `zarr` | `forebay.Tensor` of a Zarr v3 array's windows, decoded pool at 256 MiB, host |
| `vlm` | `forebay.Image(select=forebay.Patches())` and the whole images with the chat list fields, GPU |
| `npy` | `forebay.Tensor`: ragged float32 arrays stored as raw rows (the kind `(None, 16)`), with a scalar field, GPU |
| `npy-replace` | `npy` with every 100th blob 4 bytes short of whole rows, replaced whole |
| `pointcloud` | `forebay.Tensor(decoder=forebay.Decoder("pointcloud", options={"intensity": True}))`: binary PLY, GPU |
| `video` | `forebay.Clips(frames=16)` read by `forebay.Video(decode=forebay.VideoDecode.NVDEC)` of synthetic H.264 clips, GPU |
| `video-cpu` | `video` decoded by libavcodec on a CPU pipeline |
| `video-replace` | `video` with one clip in 100 failing to decode (injected), replaced whole |

The failure workloads fail about 1% of their samples at fixed rows, except `audio-replace` (2%) and
`patches-replace` (one volume in 8). The `*-replace` workloads deliver a step whose every sample failed
(`forebay.OnFailure.REPLACE_OR_ZERO`).

## Which workloads exercise which code

Derived from the module imports in `crates/forebay-augment/src`, `crates/forebay-image/src`, `crates/forebay-video/src`, `crates/forebay-runtime/src` and `crates/forebay-pipeline/src`, the bindings in `python/src`, the lane dispatch
in `Pipeline._iterate` and `forebay.python_stage.iter_python`, and the stage dispatch in `Pipeline.transform`. A
change to a row's code needs a check of every workload in that row. `image*` stands for every workload whose name
starts with `image`, and so on.

| Code | Workloads |
|---|---|
| `Pipeline._timed`, `_pipelined`, `steps()`, the stats and the outer loop | every workload |
| `forebay._bind` (the sources bound to the plan's units), `forebay.units`, `forebay.sources` | every workload |
| `Pipeline._iter_tokens`; `python/src/tokens.rs`; `forebay-tokens` `tokens.rs`; plan `tokens.rs` | `tokens`, `tokens-packed` |
| plan `packing.rs` | `tokens-packed` |
| `Pipeline._iter_tensors`; `TensorLane`; `forebay-tensor` `tensor.rs` | `tensor-*`, `image-tensor`, `image-geometric` |
| `forebay-runtime` `rows.rs` `manifest_locs` | `tensor-*`, `image-tensor`, `image-geometric`, `tokens`, `tokens-packed` |
| `Pipeline._iter_image`; `ImageLane`; `forebay-image` `image.rs` | `image*` |
| `forebay-gpu` `nvjpeg.rs` (GPU JPEG decode) | `image*` but `image-cpu` |
| `forebay_codec::image` (JPEG headers, crop plans, PNG, FBZC and AVIF images), `forebay_codec::libav` (`decode_avif_rgb`) | `image*` |
| `forebay_codec::image` CPU decode and `resample.rs` (CPU image lane) | `image-cpu` |
| `forebay_codec::pack`; `forebay.Pack` | `image-pack` |
| `Pipeline._iter_joined`, `_lane_subs`; `forebay-pipeline` `join.rs`; `forebay-source` `lib.rs` (`fanout`, the join contract); `python/src/join.rs` (the native image + tensor join) | `image-tensor`, `image-geometric` |
| `Pipeline._iter_multi`, `_whole_examples` (several image columns, raw bytes beside lanes) | none: add a workload before relying on a check |
| `Pipeline.transform`, `forebay.sizing.fuse` | `image*` |
| `forebay.augment.Augment`, `fused`; `forebay-augment` `augment_exec.rs` (GPU) | `image`, `image-fields`, `image-window`, `image-rule`, `image-augment`, `image-pack`, `image-replace` |
| `forebay.augment` `CpuAugmentExec`; `forebay-augment` `augment.rs` | `image-cpu` |
| `forebay.geometric.Geometric`; `forebay-augment` `geometric_exec.rs` | `image-geometric` |
| `forebay.kernel.Kernel`, `Pipeline.kernel`; `forebay-augment` `kernel_exec.rs` | `image-kernel` |
| `forebay-augment` `exec_buf.rs` (the stage executors' streams and uploads) | every workload of the three rows above but `image-cpu` |
| `forebay.offsets`, `forebay.RowOffsets`; `forebay-augment` `offsets.rs` | `tensor-offsets` |
| `Pipeline._iter_audio`; `AudioLane`; `forebay-audio` `audio.rs`; `forebay_codec::audio`; plan `budget.rs`, `bucket.rs` | `audio-*` |
| `Pipeline._iter_patches`; `BoxLane`; `forebay-boxes` | `patches*`, `zarr` |
| `Pipeline._iter_video`; `VideoLane`; `forebay-video` `video.rs`, `video_source.rs`, `video_pool.rs` | `video*` |
| `forebay-gpu` `nvcuvid.rs`, `decoder.rs` (NVDEC) | `video`, `video-replace` |
| `forebay-video` `video_cpu.rs` and `forebay_codec::libav` (`CpuDecoder`: libavcodec decode), `video_color.rs` (its colour conversion) | `video-cpu` |
| `forebay-core` `simd.rs` (`multiversion!`: the instruction set of the CPU stages and the video colour conversion) | `image-cpu`, `video-cpu` |
| `forebay.python_stage.iter_python`, `row_source`; `RowSource` (`forebay-runtime` `rows.rs`) | `fields`, `fields-lists`, `npy*`, `pointcloud`, `vlm`, `zarr` |
| `forebay-runtime` `rows.rs` helpers (`open_manifest`, `Locs`, `sample_rows`) and `dataset.rs` (`Dataset::open`, `fetch_manifest`) | every workload |
| `forebay-runtime` `lib.rs` (`Rank`, the plan helpers, `BatchEpochs`, `size_columns`), `tuning.rs`; `forebay-core` `trace.rs` (spans) | every workload |
| `forebay-source` `lib.rs` (`Engine`, `Feed`, `Start`, `Stop`: the lanes started from a feed) | `tokens*`, `tensor-*`, `image*`, `patches*`, `zarr` |
| `forebay-runtime` `group.rs` (`GroupPlan`, `RowGroups`) | `tokens*`, `tensor-*`, `image-tensor`, `image-geometric`, `fields*`, `npy*`, `pointcloud`, `vlm`, `patches*`, `zarr` |
| `forebay._decode`; `DecodeLane`; `forebay-runtime` `decode.rs` (`ItemEngine<D>`); `forebay-source` `decoder.rs` | `npy*`, `pointcloud`, `vlm` |
| `forebay-tensor` `npy.rs` / `forebay-image` `decode/chat_images.rs` / `forebay-pointcloud` | `npy*` / `vlm` / `pointcloud` |
| `forebay.windows` (`window_lane`) | `zarr` |
| `forebay-runtime` `window_io.rs`; plan `window.rs` (window and rule plans) | `image-window`, `image-rule` |
| plan rules (`forebay.PerBatch` and the other `forebay.types.Rule`s) | `image-rule` |
| `forebay-runtime` `decoded_pool.rs` | `zarr`, `image-window`, `image-rule` |
| `forebay-source` `example.rs` (whole-example replacement), called per batch by every lane but tokens and the row source | every workload but `tokens*` and `fields*` |
| replacement of failed examples (`forebay-source` `example.rs` policy applied) | `*-replace` |
| `forebay._forebay.inject_failures` (`forebay-runtime` `debug.rs`) | `patches-replace`, `video-replace` |
| `forebay-runtime` `device.rs`: pooled device buffers, DLPack export | every GPU workload but `npy*`, `pointcloud`, `vlm` (their lane hands host arrays to the output library) |
| `forebay-runtime` `device.rs`: `field_batch`, `field_tensors` (fields gathered by a lane) | `image-fields`, `tensor-lists` |
| `forebay-runtime` `device.rs`: `gather_fields` (`FieldGather`, list fields gathered by delivered rows) | `fields-lists`, `vlm` |
| `forebay-runtime` `footprint.rs` | `tensor-*`, `image*`, `audio-*`, `patches*`, `video*` |
| `forebay-codec` root (FBZC) and `blosc` | `tensor-fbzc`, `tensor-cpu`, `patches*`, `zarr` |
| `forebay-io` scheduler and transport | every workload but `fields` and `fields-lists`, which read no blobs |
| `forebay-plan` (the planner) | every workload |

These run in no workload: `forebay-runtime` `plan_cache.rs` and `forebay-io` `plan_cache.rs` (the cache of remote reads: a
workload needs remote storage and its credentials, which the gate does not hold), `forebay-io` `inflate.rs`, and
`forebay_index::audio` (a video clip's audio track, and the audio timeline refined at indexing).
A change to them needs a workload added first.
