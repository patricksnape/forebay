# Tuning

How many batches should Forebay read ahead? On a remote store, starting
more reads early may keep the GPU busy. On a machine with the data already
in memory, the extra buffers may take up space without saving time.

[`forebay.Tuning`][forebay.Tuning] groups the settings that affect how fast
Forebay delivers a batch while keeping its contents the same. These include
thread counts, lookahead, request sizes and buffer sizes. You can change them
when you move a pipeline to another machine.

## Tune a pipeline { #the-smallest-tune }

[`forebay.tune`][forebay.tune] tries different settings on your machine
with your pipeline. Run it once, save the result and load it for training.

```python
--8<-- "snippets/tuning_tune.py"
```

```text
--8<-- "snippets/output/tuning_tune.txt"
```

The toy sweep starts from two loader threads, `forebay.Tuning(loader=forebay.tuning.Loader(threads=2))`, so
there is something to find. A plain `forebay.tune(pipe)` starts from the pipeline's own tuning, or from
the defaults if it has none, and sweeps the knobs listed below for the pipeline's sources.

The rates are noisy on a set this small: the two runs of each trial differ by a few per cent. On real data
the runs are longer, and the default `min_gain` of 3 per cent keeps noise from being taken as a gain. The
numbers differ on every run.

## What a Tuning holds

A `Tuning` is a set of sections, each a class in the `forebay.tuning` module. Every field defaults to `None`,
which keeps the default value. `str(tuning)` prints only the fields that are set, by dotted name.

```python
t = forebay.Tuning(
    loader=forebay.tuning.Loader(threads=12, lookahead=8),
    image=forebay.tuning.Image(staging_buffers=8),
    text={forebay.keys.tokens_of("caption"): forebay.tuning.Text(workers=4)},
)
# Tuning(loader.threads=12, loader.lookahead=8, image.staging_buffers=8,
# text.caption_tokens.workers=4)
print(t)
```

| Section | Fields | What they do |
|---|---|---|
| [`loader`][forebay.tuning.Loader] | `threads`, `lookahead`, `max_batches_out`, `prefetch` | decode or worker threads per source; batches planned and read ahead; finished batches held; batches gathered and mapped ahead on helper threads |
| [`io`][forebay.tuning.IO] | `io_limit`, `io_threads`, `part_mb`, `max_inflight_mb`, `coalesce_kb`, `inline_first`, `read_arena_mb`, `cache_mb`, `cache_store`, `cache_dir`, `cache_prefetch` | concurrent requests; worker threads of the IO runtime; the size above which a read is split into parallel parts; bytes requested but not yet received; the gap across which reads of one file or object merge into one request; whether single-part reads are polled on the caller first; every source's read arena; the cache of a remote dataset, where it keeps the items (disk, RAM, or files read straight into GPU memory), its directory, and whether it fetches the plan's coming reads ahead |
| [`image`][forebay.tuning.Image] | `staging_mb`, `staging_buffers`, `decode_chunk`, `hw_jpeg_batch`, `hw_jpeg_workers`, `gpu_huffman_px`, `gpu_pool_mb` | size and number of the pinned staging buffers; decode jobs per pull; batched nvJPEG (`jpeg=forebay.On.HARDWARE`); the image size above which nvJPEG decodes Huffman on the GPU (`jpeg=forebay.On.GPU`); the GPU decoded pool for window plans |
| [`video`][forebay.tuning.Video] | `sessions`, `cpu_decoders`, `cpu_decode_nice`, `hybrid_extra_mb`, `gpu_pool_mb` | NVDEC sessions; CPU decode workers for CPU or hybrid decode, and their priority against the sessions; VRAM for hybrid output; the GPU decoded pool |
| [`tensor`][forebay.tuning.Tensor] | `chunk_mb`, `local_staged_mb`, `remote_staged_mb`, `local_window`, `remote_window`, `pinned_mb` | the streaming chunk; bytes staged in flight (small for local files, so chunks stay in L3; latency x bandwidth for remote ones); chunks in flight per read; the pinned memory that FBZC items decompressed on the CPU go into on a GPU |
| [`pools`][forebay.tuning.Pools] | `decoded_pool_mb`, `gpu_pool_mb` | the host pool of decoded samples for audio and boxes; the GPU pool of decompressed volume chunks for boxes (256 MiB by default with GPU decompression), or of whole raw tensor columns (off by default) |
| [`stages`][forebay.tuning.Stages] | `threads` | worker threads of the built-in stages (`.transform`, `.mixup`, `.mosaic`, `.heatmaps`) on a CPU pipeline; each pipeline has its own pool, which defaults to all cores |
| [`python`][forebay.tuning.Python] | `threads`, `lookahead`, `steps_in_flight`, `pinned_mb` | `forebay.Python(fn)`, decoders and windows of arrays: threads calling `fn` (or decoding), steps planned ahead, and steps read (by a decoder, also decoded) at once; the pinned memory a decoder on a GPU decodes into |
| `text` | `{key: `[`Text`][forebay.tuning.Text]`(workers)}` | tokenizer processes for each tokenizing [`forebay.Text`][forebay.Text] source, keyed by the key of its tokens (`forebay.keys.tokens_of(name)`, `<name>_tokens`) |

`io.coalesce_kb` applies to every source. Two reads of one file or object merge into one request when at most
this many KiB lie between them, and the request also reads those bytes. The default comes from where the
data is: 16 KiB for local files, where a read costs a system call and every byte of the gap is copied, and
256 KiB for remote stores, where each request costs a round trip. Raise it for hard disks and network
filesystems, where a seek or a request costs more than reading the gap.

A pipeline can have several `forebay.Text` sources, each with its own knob, so `text` is keyed by the name each
source already gives its tokens: their batch key. A `text` entry that names no tokens of the pipeline raises an
error.

One saved `Tuning` is a whole machine profile. A pipeline's loader knobs always come from its tuning, so a
new tuning replaces the old one entirely; it is not merged. Each section class's docstring gives each
field's default and when to raise it.

## Saving, loading, passing

```python
rep.tuning.save(
    "~/.config/forebay/tuning-gpu0.json", note="A100, imagenet primed"
)
t = forebay.Tuning.load("~/.config/forebay/tuning-gpu0.json")
```

The file is JSON: one object per section with its set fields, plus a free-text note. The output above shows
one. `load` raises on sections and keys it does not know, so a file from another version fails loudly.
Forebay reads a file only when you call `load`. There is no environment variable and no implicit config
directory.

There are two ways to apply a tuning, and the snippet above uses both:

- Pass it to the output: `pipe.to_torch("cuda:0", tuning=t)`. `to_jax`, `to_dlpack` and `to_numpy` take the
  same argument.
- Call [`pipe.tuned(t)`][forebay.Pipeline.tuned] on a finished pipeline; `tuned(None)` clears it. This also
  works for pipelines with `forebay.Python` sources, which have no `to_torch` to pass it to.

`Pipeline.explain()` reports the tuning in effect. When the loader waits on data and the defaults are in
place, its first finding is to run `forebay.tune` ([Explain and check](explain.md)).

## What forebay.tune does

`forebay.tune` sweeps the knobs one at a time, in grid order. For each value it runs the
pipeline for at least `batches` batches and `min_seconds` seconds. Most values make no difference, so
a value's first run stops after about a second unless it is ahead of the first second of the current best. Only a
value that stays ahead runs again, `repeats` times in all, and its median counts. A value replaces the current best if
it is at least `min_gain` (3 per cent) faster, also after `forebay.tune` has measured the current best once more. The next knob starts from the values
kept so far. The result is a
[`TuneReport`][forebay.tuning.TuneReport]:

| Field | Meaning |
|---|---|
| `tuning` | the best `Tuning` found |
| `baseline`, `best` | samples per second with the starting tuning and with `tuning` |
| `trials` | one `Trial` per value, with `knob`, `value`, `rate` (an estimate if the run stopped early), `runs`, `kept`, `ram_gb`, and `rejected` (why it was not measured) |
| `gbps` | delivered device GB/s for each tuning tried |
| `ram_budget_gb` | the RAM budget used |

`print(report)` shows the report, as above. The default grid, `forebay.tuning.default_grid(pipe)`, depends
on the pipeline's sources and where the dataset is stored:

- the tensor source: `tensor.local_staged_mb` and `tensor.local_window`, or `tensor.remote_staged_mb` and
  `tensor.remote_window` for remote sources;
- the image, audio and box sources: `loader.threads`, from half to one and a half times the core count;
- the `forebay.Python` source: `python.steps_in_flight` and `python.threads`;
- the image source: `image.staging_buffers` and `image.decode_chunk`, plus `image.hw_jpeg_batch` and
  `image.hw_jpeg_workers` for hardware JPEG, and `image.gpu_huffman_px` for GPU JPEG;
- the video source: `video.sessions` with NVDEC or hybrid decode on a GPU; `video.cpu_decoders` and
  `loader.lookahead` (16 to 128 batches) with CPU or hybrid decode; and `video.hybrid_extra_mb` with hybrid
  decode on a GPU;
- pipelines of tensors and tokens alone, on a processor with several last-level caches: `loader.placement`, which
  keeps the pipeline's threads on the cores that share a cache with the loop
  ([`forebay.options.Placement.LOOP_CACHE`][forebay.options.Placement]);
- each tokenizing `forebay.Text` source: `text.<key>.workers`, by the key of its tokens;
- always `loader.lookahead`, `io.io_threads` and `io.part_mb`, with `io.io_limit` added for remote sources.

A knob is named by its section and field, in the grid as in `report.trials` and `Tuning.set()`.

`stages.threads` is not in the default grid, because its default, all cores, is already close to the best.
On a 12-thread Ryzen 5 3600 it came within 2 per cent of the best value for images with `.transform`, both
light and with blur, and for K400 video with `.transform`. Fewer threads cost up to 57 per cent. Sweep it with
`grid={"stages.threads": [...]}` on a machine where the stages share the cores with other work.

To sweep your own values, pass a grid such as `grid={"loader.threads": [4, 8, 12]}`; to begin from another
tuning, pass `start=`. Knobs are tried independently, so an interaction between two knobs is found only if
the first knob's new value is kept.

**Budget.** A trial may add at most `ram_budget_gb` of host RAM. The default is a quarter of the RAM
available when tuning starts, with cgroup limits taken into account. A trial that goes over the budget stops
early and is not a candidate. Neither are that knob's larger values, since deeper look-ahead and bigger
windows only hold more. A value the GPU cannot hold (out of memory) is not a candidate either, and the sweep
moves on to the next value. Each trial's RAM is in `report.trials`. On a shared machine, or when the
pipeline holds large pools, run the sweep in its own memory-capped unit (`systemd-run --user
-p MemoryMax=...`), so one overrun cannot take the session with it.

**Time.** A run that stops early measures for about a second, and a whole one for at least `min_seconds`, 3 s by
default. Starting and stopping the pipeline comes on top. A grid costs at most `N x repeats x min_seconds` plus a
baseline and one more run per value kept, and usually well under half of that. The toy sweep above is 4 values at 0.3 s and takes a few
seconds. The default grid for an image pipeline is some 25 values. The sweep measures what it reads, so warm
the page cache the way the real run will have it.

## Why runtime, not constants

The best values differ between machines and datasets. On the dev box, 3 `image.staging_buffers`
held a primed ImageNet pipeline at 15k images/s and 8 reached 22k. The [loader zoo](../examples/index.md) shows
the same:

- hybrid video wants more look-ahead;
- an A100 box peaked at three quarters of the cores on the data as it is, and at all of them primed;
- on LVIS, 6 threads beat 9 or 12, because SMT adds nothing at that image size;
- on a local object store with 20 ms latency, `forebay.tune` found +3 to +23 per cent on tensors, from
  `remote_window`, the part size and one IO thread.

A constant tuned on one box would be wrong on the next. So settings that depend on the machine live with
the machine, in a JSON profile you generate there, never in the library or the environment.

`forebay.tune` also tells you when there is nothing to find. It kept the defaults for `lerobot_pusht`, which ran
at 29,092/s as it is and 29,021/s when the defaults it kept were measured again. The table of results in [Performance](../performance/index.md)
separates what tuning alone gave (`landmarks_rwsa`, 10,362 to 13,962/s) from what [priming](priming.md) added.

## Limits

- `forebay.tune` tunes speed knobs, not the plan. Shuffle, window and batch size change what is read, and
  `Pipeline.tradeoffs()` is the tool for those ([Explain and check](explain.md)).
- It measures the delivery of batches to the GPU, with no training step. If your step is the bottleneck, a
  faster loader gains nothing; `Pipeline.ceiling()` measures that.
- Sweeping one knob at a time is a coordinate search. It can miss a combination that pays only when two
  knobs move together.
- A tuning is for one machine and one pipeline shape. Run it again when the GPU, the storage or the data
  layout changes, for instance after [priming](priming.md).
