# FAQ and troubleshooting

Every error message below is quoted as forebay raises it. Text shown as `...` is the part that varies.

## Install

### `RuntimeError: no NVIDIA driver found (libcuda.so.1 could not be loaded)`

Every wheel loads the NVIDIA driver at run time. `import forebay` therefore works anywhere, and this
error comes from the first call that needs a GPU. Either the machine has no NVIDIA driver, or the container
cannot see it, or the pipeline asked for a GPU it does not have. Run `nvidia-smi` in the same shell to
check. Install the driver (not the CUDA toolkit), or run on the CPU. `.to_numpy()`, `.to_torch("cpu")` and
`.to_dlpack(None)` run every lane and built-in stage without CUDA
([Without a GPU](../getting-started/outputs.md#without-a-gpu)).
`forebay._forebay.cuda_driver_present()` checks for the driver without side effects.

### Which driver: CUDA 12 or 13?

Either. The wheel needs a driver that supports CUDA 12 or 13, and a GPU of compute capability 7.5 or
newer, which means Turing and later. The built-in kernels are compiled from PTX for the actual GPU on first
use, and the result is cached. The CUDA version matters only for the optional NVIDIA libraries below, which
must match the driver.

### nvJPEG or nvCOMP not found

GPU JPEG decode (`forebay.Jpeg.GPU` and `forebay.Jpeg.HARDWARE`) and GPU decompression
(`forebay.Decompress.GPU`) use NVIDIA libraries that the wheel does not contain. The error messages name
the pip package to install.

```text
nvJPEG not found (...): install the CUDA toolkit or pip install nvidia-nvjpeg-cu13
decompress=forebay.Decompress.GPU needs nvCOMP: pip install nvidia-libnvcomp-cu13 (CUDA 13) or -cu12
```

Choose the `cu12` or `cu13` extra in the [installation instructions](../getting-started/install.md) to install both libraries for your driver. A PyTorch or
JAX build for CUDA brings the same libraries. With the default, `forebay.Decompress.AUTO`, a missing nvCOMP
selects the CPU path instead of raising. The default JPEG decoder is the CPU one, `forebay.Jpeg.CPU`, which
needs nothing.

### Building from source

You need Python 3.12 or newer, a Rust toolchain, and the development files of FFmpeg's libavcodec and
libavutil and of libjpeg-turbo 3. You do not need the CUDA toolkit, because the driver and NVIDIA's
libraries are loaded at run time. [Building from source](../development/building.md) has the details.

### macOS

The macOS arm64 wheel is the same build as the others. macOS has no NVIDIA driver, so pipelines deliver
with `to_numpy()` or `to_torch("cpu")` and run decode, augmentation and every lane on the CPU.

## Common errors

### `TypeError: Pipeline.image(resize_on=): strings are not accepted, pass forebay.ResizeOn.CPU (got 'cpu')`

Option arguments are enum members such as `forebay.Shuffle.GLOBAL`, `forebay.ResizeOn.CPU` and
`forebay.Jpeg.GPU`, never strings. The error names the argument and a valid member. For example,
`Plan(shuffle='window')` says `strings are not accepted, expected forebay.Shuffle.GLOBAL,
forebay.Shuffle.NONE, forebay.Runs, forebay.Blocks`. The [options reference](../reference/options.md) lists
the members of each option.

### `ValueError: stream 0 is ambiguous: pass 1 for the legacy default stream, 2 for the per-thread one, or a CUstream handle`

`GpuTensor.export` and `__dlpack__` take a CUDA stream handle, and `0` could mean either default stream.
DLPack has the same rule. Pass `1`, `2` or `torch.cuda.current_stream().cuda_stream`
([Raw pointers and streams](../guides/dlpack.md)).

### `RuntimeError: tensor already exported`

A `GpuTensor`, the array type that `.to_dlpack()` delivers, is handed over once, to one DLPack consumer
or one `export()`. Convert each batch array once, for example with `x = torch.from_dlpack(batch["image"])`,
and then use `x`. After the handover the consumer owns the buffer, and forebay gets it back when the
consumer drops it. For arrays you want to read twice, use `.to_torch()` or `.to_numpy()`.

### The loop stops after a few steps, and 30 s later: `the training loop has held all N output batch buffers for 30 s`

```text
forebay: the training loop has held all 4 output batch buffers for 30 s; if it keeps batches (e.g. a list of tensors), clone what you keep or raise max_batches_out
```

The lane writes each batch into a pooled buffer and cannot reuse a buffer you still hold. A loop that
appends `batch["image"]` to a list, a replay buffer or a logger keeps the pool's buffers. When it holds all
of them, the lane has none to write into. Call `.clone()` on what you keep, or raise `max_batches_out` by
the number of batches you keep ([Memory and caching](../concepts/memory.md#what-holding-batches-costs)).
The output of a stage such as `.transform` or `.map` is not pooled, so keeping it does not stall.

A different 30 s message, `forebay image lane: waited 30 s for step N: IO has dispatched steps < M ...`,
means a read or decode is not finishing. The line also prints the state of the read arena and of the IO
scheduler. The usual cause is a slow or hung store, and `pipe.stats()["io"]` shows its retries and latency.
The other common cause is a read arena too small for the batch. Its size is the `read_arena_mb` field of
`forebay.tuning.Image`.

### Relative file paths in `index_table` / `index_files`

Relative paths in the rows you pass resolve against the dataset, which is the first argument, and not
against the current directory. Indexing `data/images/cat/001.jpg` into `data/train_ds` looks for
`data/train_ds/data/images/cat/001.jpg`. When the files live elsewhere, pass absolute paths (from
`os.path.abspath`) or URIs, as the [training example](../examples/train.md) does.

### `RuntimeError: forebay: Pipeline.image(resize_on=forebay.ResizeOn.GPU) needs a CUDA device, and this pipeline runs on the CPU ...`

A pipeline runs on the CPU when it ends in `to_numpy()` or `to_torch("cpu")`, or has no `to_*()` call. A
GPU-only option on such a pipeline raises an error that names the option and the way out. forebay never
falls back silently. The same message covers GPU and hardware JPEG decode, `forebay.Decompress.GPU`, NVDEC
and hybrid video decode, and `gpu_pool_mb`. Drop the option, use its `AUTO` or `CPU` value, or pick a GPU.
On a machine with a GPU, the cause is a missing `to_torch("cuda")`.

### `RuntimeError: forebay: the KernelStage stage runs on a CUDA device only so far; the CPU path ... runs .map / .text stages`

[`Pipeline.kernel`][forebay.Pipeline.kernel] runs Triton kernels, which need a GPU. On the CPU, use
`.map` with NumPy or torch CPU ops instead ([Custom kernels and .map](../guides/kernels.md)).

### `RuntimeError: manifest .../_forebay: io: No such file or directory`

The `Dataset` path has no manifest. A `Dataset` reads nothing when it is constructed, so the error
appears at the first iteration. Index the data first ([Getting data in](../guides/ingest.md)). For remote
data, check the URI and the credentials.

### `ValueError: global batch 10 is not divisible by data-parallel size 4`

The plan's batch size is the global batch, and each rank reads `batch // size`
([Multi-GPU](../guides/multi-gpu.md)). Choose a global batch size divisible by the number of ranks. The `Plan` constructor
also checks that the rank index is in the range `0 <= r < size`.

### A video decoder fails at startup

If iteration reports a CPU or NVDEC worker startup error, read the underlying cause in the
exception. A large clip can exhaust GPU memory before the first batch arrives. Reduce the
batch size or clip dimensions, or select `VideoDecode.CPU` and keep the CUDA output if the model
needs GPU tensors. The [TalkVerse comparison](../examples/s2v_talkverse.md) shows how memory use
varies across decoders for the same large clips.

## Determinism and resume

### Is a run reproducible?

Yes. The plan, meaning which rows are read and in which order, is a pure function of the dataset, seed,
shuffle and sampling spec. The per-sample augmentation draws are a function of the seed and the sample's
position. Neither depends on threads, the number of GPUs, timing, or whether the run was resumed.

Two things are not covered. One is your model's own non-determinism. The other is the difference between
the GPU decode and resize kernels and the CPU ones, which stay within a few levels of each other
([Where batches go](../getting-started/outputs.md#without-a-gpu)). Two stages, `Mosaic` and `Mixup` in
`BATCH` mode, depend on the composition of the batch. They are reproducible but not invariant to the number
of ranks ([Augmentation](../guides/augment.md#determinism)).

### How do I resume mid-epoch?

Save `pipe.state_dict()` with the model checkpoint, then call `pipe.load_state_dict(state)` on a new
pipeline. Alternatively, start at a step with `pipe.iter(start_step=n)`. The state names the next step, and
it works on a different number of GPUs ([Dataset, Plan, Pipeline](../concepts/model.md#exact-resume)). The
[training example](../examples/train.md) resumes mid-epoch and checks the batches. Every iteration of a
pipeline object starts at its resume point, not where the previous iteration stopped.

### Can I reuse an index or checkpoint after upgrading forebay?

A manifest version identifies a revision of your dataset. forebay also checks the manifest's
on-disk format when it opens the dataset. If an upgrade reports an unsupported format version,
keep the original data and rebuild the index with the new release. For a primed dataset, you can
rerun the original priming pipeline into a new directory. See [manifest versions](../concepts/manifest.md).

Save the forebay package version and pipeline configuration with your training checkpoint.
`load_state_dict` checks the plan fingerprint in the saved state. If it reports a mismatch,
use the reported fields to reconstruct the original plan. For a long-running experiment, try the
upgrade on a saved checkpoint and compare the next batch's row IDs before switching the training job.
See [exact resume](../concepts/model.md#exact-resume).

### Why do I get the same batches every run?

This is by design. The seed is the plan's `seed` argument, which defaults to 0. Change it for each run to
get different data orders.

## Performance

### Why is my loader slow?

Start with [`pipe.explain()`][forebay.Pipeline.explain] after a few hundred samples. It says whether the
loop waited on the loader (`loader-bound`) or not (`training-bound`), what the loader spent its time on, and
what to change. [`pipe.ceiling(step)`][forebay.Pipeline.ceiling] measures the speed that no loader change
can exceed. The next steps are [tuning](../concepts/tuning.md) with `forebay.tune`,
[priming](../concepts/priming.md) the data at the training resolution, and, for storage with high latency,
changing the [shuffle](../concepts/shuffle.md). The [performance page](../concepts/performance.md) walks
through them in order. Warm the page cache before measuring
([Memory and caching](../concepts/memory.md#the-page-cache)).

### Does `lookahead` / `threads` / `max_batches_out` fix it?

Rarely. `threads` defaults to the machine's core count and `lookahead` to 4. `forebay.tune` measures
these and the other IO knobs for your pipeline and machine. `max_batches_out` affects memory, not speed.

## Other libraries

### PyTorch Lightning / Accelerate / a `DataLoader` API

A forebay pipeline is not a `torch.utils.data.DataLoader`. It yields `(step, batch)` pairs where `batch`
is a dict, it already puts the batch on the GPU, and it shards by the plan's rank. In a custom loop the
change is one line, `for step, batch in pipe`. For a framework that wants an iterable of batches, wrap each
epoch as `(batch for _, batch in pipe.epoch(e))` and leave the sharding to forebay. Do not also hand it to a
`DistributedSampler`, and tell the framework not to replace the sampler or move the batch. This combination
has not been tested in this repository, so check that the framework does not re-shard or copy.

### JAX, TensorFlow, CuPy

`.to_jax(device)` gives `jax.Array`s on that GPU without a copy. `.to_dlpack(device)` gives forebay
tensors that any DLPack consumer takes, once each. CuPy reads them with `cupy.from_dlpack`, and TensorFlow
with `tf.experimental.dlpack.from_dlpack(t.__dlpack__(stream=s))`. `export()` gives a raw pointer for
PyCUDA, Numba or C. On forebay's side, all three need nothing but NumPy
([Where batches go](../getting-started/outputs.md), [Raw pointers and streams](../guides/dlpack.md)). With
JAX, `.map` stages do not overlap on a CUDA stream and run inline. On a CPU-only machine, use
`.to_numpy()`.

## Customising

### How do I use my own Python transform?

There are three levels ([Custom kernels and .map](../guides/kernels.md)).

- [`.map`][forebay.Pipeline.map] calls your function on every batch, on the GPU tensors, and returns the
  new batch. To overlap with the training step, the function should queue only GPU work and avoid calls
  such as `.item()`.
- [`.python`][forebay.Pipeline.python] is a lane that calls your function on each row, in threads. It is
  for formats forebay does not decode, such as those read with OpenCV or `pydicom`, and keeps forebay's
  planning, IO and resume.
- [`.kernel`][forebay.Pipeline.kernel] runs your own Triton kernel. It is the fastest, and runs on the GPU
  only.

Python stages hold the GIL. Batch-level torch code is fine inside a `.map`, but per-sample Python loops are
not.

### Can I add a column / label from my own table?

`batch["row"]` is the dataset row of each sample, so you can index your own side table with it.
`Pipeline.fields` adds columns of the dataset itself to the batch
([Dataset, Plan, Pipeline](../concepts/model.md#what-a-batch-contains)).

## Debugging a batch

- **What will it read?** [`pipe.plan_view`][forebay.Pipeline.plan_view] lists the rows, labels, bytes and
  requests for each step from dataset metadata on the CPU. You query it with SQL
  ([Querying the plan](../guides/plan-view.md)). `pipe.check()` finds specs the data cannot meet before the
  first read.
- **Why was a sample skipped or replaced?** `forebay.debug(log=True)` prints the reason for each one.
  `batch["failures"]` and `batch["skipped"]` count them. The output's `max_failures` and `max_failure_rate`
  limits stop a run that is consuming bad data. `forebay.debug(no_skip=True)` and `verify=True` are for
  video decode problems.
- **Where does the time go?** `with forebay.trace("run.json"):` records per-item decode, the lanes'
  waits and your step as a Chrome trace, which you open in ui.perfetto.dev. Under Nsight Systems the same spans appear as NVTX
  ranges ([Explain and check](../concepts/explain.md#trace-and-debug)).
- **What did my augmentation do to a sample?** `forebay.augment.params(ops, seed, positions, H, W)` returns
  the draws, such as the crop
  box and jitter factors, for any positions ([Augmentation](../guides/augment.md#determinism)).

## Still stuck

When you report a problem, include what `pipe.explain()` and `pipe.stats()` print, the forebay version
(`forebay.__version__`), the driver (`nvidia-smi`), and whether the same pipeline runs with `.to_numpy()`.
In most cases these separate a data problem from a GPU problem.
