# Tuning

Some settings change how fast the loader runs and never what it delivers: threads, look-ahead, request
sizes, staging buffers, decoder counts, pools. Their best values depend on the machine (core count, cache
size, DRAM and PCIe bandwidth, NIC, and for object storage the request latency), so forebay does not guess
them and does not compile them in. All of them, and only they, live in [`forebay.Tuning`][forebay.Tuning],
set at run time; the lanes and outputs take only options that change the batches. [`forebay.tune`][forebay.tune]
measures them on your machine with your pipeline. Use it once per machine and pipeline shape, save the
result, load it in training.

## The smallest tune

```python
--8<-- "snippets/tuning_tune.py"
```

```text
--8<-- "snippets/output/tuning_tune.txt"
```

The toy sweep starts from `forebay.Tuning(loader=forebay.tuning.Loader(threads=2))` so there is something to find. A plain `forebay.tune(pipe)`
starts from the pipeline's own tuning, else the defaults, and sweeps the knobs below for its lanes. The
rates are noisy on a set this small (the two runs of each trial differ by a few per cent); on real data runs
are longer and the default 3 per cent `min_gain` guards against keeping noise.
The numbers differ on every run.

## What a Tuning holds

A `Tuning` is made of sections, one class each in the `forebay.tuning` module. Every field defaults to
`None`, which keeps the default; `str(tuning)` prints only what is set, by dotted name.

```python
t = forebay.Tuning(
    loader=forebay.tuning.Loader(threads=12, lookahead=8),
    image=forebay.tuning.Image(staging_buffers=8),
    text={"caption_tokens": forebay.tuning.Text(workers=4)},
)
print(t)   # Tuning(loader.threads=12, loader.lookahead=8, image.staging_buffers=8, text.caption_tokens.workers=4)
```

| Section | Fields | What they do |
|---|---|---|
| [`loader`][forebay.tuning.Loader] | `threads`, `lookahead`, `max_batches_out`, `prefetch` | decode / worker threads per lane; batches planned and read ahead; finished batches held; batches gathered and mapped ahead on helper threads |
| [`io`][forebay.tuning.IO] | `io_limit`, `io_threads`, `part_mb`, `max_inflight_mb`, `inline_first` | concurrent requests; worker threads of the IO runtime; reads above `part_mb` split into parallel parts; bytes requested but not received; poll single-part reads on the caller first |
| [`image`][forebay.tuning.Image] | `staging_mb`, `staging_buffers`, `decode_chunk`, `read_arena_mb`, `hw_jpeg_batch`, `hw_jpeg_workers`, `gpu_pool_mb` | pinned staging per buffer and how many; decode jobs per pull; read arena; batched nvJPEG (`jpeg=forebay.Jpeg.HARDWARE`); GPU decoded pool for window plans |
| [`video`][forebay.tuning.Video] | `sessions`, `cpu_decoders`, `cpu_decode_nice`, `hybrid_extra_mb`, `gpu_pool_mb` | NVDEC sessions; CPU decode workers (CPU / hybrid decode) and their priority against the sessions; VRAM for hybrid output; GPU decoded pool |
| [`tensor`][forebay.tuning.Tensor] | `chunk_mb`, `local_staged_mb`, `remote_staged_mb`, `local_window`, `remote_window` | streaming chunk; bytes staged in flight (small for local files so chunks stay in L3, latency x bandwidth for remote); chunks in flight per read |
| [`pools`][forebay.tuning.Pools] | `decoded_pool_mb` | audio and patches: host pool of decoded samples (default off) |
| [`stages`][forebay.tuning.Stages] | `threads` | worker threads of the built-in stages (`.augment`, `.geometric`, `.mixup`, `.mosaic`, `.heatmaps`) on a CPU pipeline; a pool of its own per pipeline, default all cores |
| [`python`][forebay.tuning.Python] | `threads`, `lookahead`, `steps_in_flight` | the `.python(fn)` lane: threads calling `fn`, steps planned ahead, steps whose reads run at once |
| `text` | `{out: `[`Text`][forebay.tuning.Text]`(workers)}` | per `.text` stage, by its output name (`out=`, default `f"{column}_tokens"`): tokenizer processes |

A text stage is the only thing a pipeline can have several of with its own knob, so it is addressed by the
name it already has, its output key. A `text` entry that names no stage of the pipeline raises.

One saved `Tuning` is a whole machine profile: a pipeline's loader knobs are always its tuning's, so
passing a new tuning replaces the old one whole. The docstring of each section class has each field's
default and when to raise it.

## Saving, loading, passing

```python
rep.tuning.save("~/.config/forebay/tuning-gpu0.json", note="A100, imagenet baked")
t = forebay.Tuning.load("~/.config/forebay/tuning-gpu0.json")
```

The file is JSON, one object per section with its set fields, and a free-text note (the output above
shows one). `load` raises on sections and keys it does not know, so a file from another version fails
loudly. forebay reads a file only
when you call `load`: no environment variable, no implicit config directory.

Apply it either way (the snippet above does both):

- `pipe.to_torch("cuda:0", tuning=t)`, and the same argument on `to_jax`, `to_dlpack` and `to_numpy`;
- [`pipe.tuned(t)`][forebay.Pipeline.tuned] on a finished pipeline. `tuned(None)` clears it. It also works
  for pipelines with `.python()` stages, which have no `to_torch` to pass it to.

`Pipeline.explain()` prints the tuning in effect, and when the loader waits on data with the defaults
in place its first finding is to run `forebay.tune` ([Explain and check](explain.md)).

## What forebay.tune does

Knobs are swept one at a time, in the order of the grid. For each value it runs the pipeline for at
least `batches` batches and `min_seconds`, `repeats` times, and takes the median samples per second. A
value replaces the current best only if it is `min_gain` (3 per cent) faster; the next knob starts from
the kept values. The result is a [`TuneReport`][forebay.tuning.TuneReport]:

| Field | Meaning |
|---|---|
| `tuning` | the best `Tuning` found |
| `baseline`, `best` | samples per second with the starting tuning and with `tuning` |
| `trials` | one `Trial` per value: `knob`, `value`, `rate`, `runs`, `kept`, `ram_gb`, and `rejected` (why it was not measured) |
| `gbps` | delivered device GB/s per tuning tried |
| `ram_budget_gb` | the RAM budget used |

`report.text()` prints it, as above. The default grid (`forebay.tuning.default_grid(pipe)`) depends on the
pipeline's lanes and source:

- tensor lane: `tensor.local_staged_mb` and `tensor.local_window`, or for remote sources
  `tensor.remote_staged_mb` and `tensor.remote_window`;
- image, audio and patches lanes: `loader.threads` (half to one and a half times the core count);
- python lane: `python.steps_in_flight` and `python.threads`;
- image lane: `image.staging_buffers`, `image.decode_chunk`, and for hardware JPEG `image.hw_jpeg_batch` and
  `image.hw_jpeg_workers`;
- video lane: on a GPU with NVDEC `video.sessions`; with CPU or hybrid decode `video.cpu_decoders`,
  `loader.lookahead` and `video.hybrid_extra_mb`;
- each tokenizing `.text` stage: `text.<out>.workers`;
- always `loader.lookahead`, `io.io_threads`, `io.part_mb`; remote sources add `io.io_limit`.

A knob is named by its section and field, in the grid as in `report.trials` and `Tuning.set()`.
`stages.threads` is not in the default grid: on a 12-thread Ryzen 5 3600, all cores (the default) came within
2 per cent of the best value for images + `.augment` (light and with blur) and K400 video + `.augment`, while
fewer threads cost up to 57 per cent. Sweep it with `grid={"stages.threads": [...]}` on a machine where the
stages share the cores with other work.

Pass `grid={"loader.threads": [4, 8, 12]}` for your own, `start=` to begin elsewhere. Knobs are tried
independently, so interactions between two knobs are only found if the first is kept.

**Budget.** A trial may add at most `ram_budget_gb` of host RAM (default a quarter of the RAM available
when tuning starts, cgroup limits included). A trial over it stops early and is not a candidate, and
neither are that knob's larger values (deeper look-ahead and bigger windows only hold more). A value
the GPU cannot hold (out of memory) is rejected the same way. Each trial's RAM is in `report.trials`.
On a shared machine, or when the pipeline holds large pools, run it in its own memory-capped unit
(`systemd-run --user -p MemoryMax=...`) so one overrun cannot take the session with it.

**Time.** One run takes at least `min_seconds` (3 s by default), so a grid of N values costs about
`N x repeats x min_seconds` plus a baseline. The toy sweep above is 4 values at 0.3 s and takes a few
seconds; the default grid for an image pipeline is some 25 values. Warm the page cache the way the real
run will have it, since the sweep measures what it reads.

## Why runtime, not constants

The right `image.staging_buffers` is not the same on two machines: 3 left a baked-ImageNet lane at 15k images/s
and 8 reached 22k on the dev box. In the zoo, hybrid video wants more look-ahead, an A100 box peaked
at three quarters of the cores as-is and all of them baked, 6 threads beat 9 or 12 on LVIS because SMT
adds nothing at that image size, and on a local object store with 20 ms latency `forebay.tune` found +3 to
+23 per cent on tensors (`remote_window`, part size, one IO thread). A constant tuned on one box would be
wrong on the next. Settings that depend on the machine therefore live where the machine is: a saved JSON
profile you generate there, never in the library or the environment.

`forebay.tune` also says when there is nothing to find: it kept the defaults for `lerobot_pusht` (29,092/s
as-is, 29,021/s tuned), and the table of results in [Performance](../performance/index.md) separates
what tuning alone gave (`landmarks_rwsa` 10,362 to 13,962/s) from what a [bake](bake.md) added.

## Limits

- It tunes speed knobs, not the plan: shuffle, window and batch size change what is read, and
  `Pipeline.tradeoffs()` is the tool for those ([Explain and check](explain.md)).
- It measures delivery of batches to the GPU, with no training step. If your step is the bottleneck, a
  faster loader gains nothing (`Pipeline.ceiling()` measures that).
- Sweeping one knob at a time is a coordinate search: it can miss a combination that only pays when two
  knobs move together.
- A tuning is for a machine and a pipeline shape; re-run it when the GPU, storage or data layout
  changes (after a [bake](bake.md), for instance).
