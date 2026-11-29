# FAQ and troubleshooting

Every error message below is quoted as forebay raises it (text in `...` is the part that varies).

## Install

### `RuntimeError: no NVIDIA driver found (libcuda.so.1 could not be loaded)`

Every wheel loads the NVIDIA driver at run time, so `import forebay` works anywhere and the
first call that needs a GPU says this. Either the machine has no NVIDIA driver (or the container does not
see it: check `nvidia-smi` in the same shell), or the pipeline asked for a GPU it does not have. Install the
driver (not the CUDA toolkit), or run on the CPU: `.to_numpy()`, `.to_torch("cpu")` and `.to_dlpack(None)`
run every lane and built-in stage without CUDA ([Without a GPU](../getting-started/outputs.md#without-a-gpu)).
`forebay._forebay.cuda_driver_present()` is the check without side effects.

### Which driver: CUDA 12 or 13?

Either. The wheel needs a driver that supports CUDA 12 or 13 and a GPU of compute capability 7.5 or newer
(Turing and later); the built-in kernels are compiled for the actual GPU from PTX on first use and cached.
The CUDA version matters only for the optional NVIDIA libraries below, which must match the driver.

### nvJPEG or nvCOMP not found

GPU JPEG decode (`forebay.Jpeg.GPU`, `forebay.Jpeg.HARDWARE`) and GPU decompression (`forebay.Decompress.GPU`) use NVIDIA
libraries the wheel does not contain. The messages name the pip package:

```text
nvJPEG not found (...): install the CUDA toolkit or pip install nvidia-nvjpeg-cu13
decompress=forebay.Decompress.GPU needs nvCOMP: pip install nvidia-libnvcomp-cu13 (CUDA 13) or -cu12
```

`pip install "forebay[cu12]"` or `"forebay[cu13]"` installs the pair for your driver; a PyTorch or JAX build
for CUDA brings the same libraries. With `decompress=forebay.Decompress.AUTO` (the default) a missing nvCOMP
selects the CPU path instead of raising. The default JPEG decoder is the CPU one (`forebay.Jpeg.CPU`), which
needs nothing.

### Building from source

You need Python 3.12+, a Rust toolchain, and the development files of FFmpeg's libavcodec / libavutil and
libjpeg-turbo 3; no CUDA toolkit (the driver and NVIDIA's libraries are loaded at run time). Details: [Building from source](../development/building.md).

### macOS

The macOS arm64 wheel is the same build as the others; macOS has no NVIDIA driver, so pipelines run their CPU
paths (`to_numpy()`, `to_torch("cpu")`): decode, augmentation and every lane on the CPU.

## Common errors

### `TypeError: Pipeline.image(resize=): strings are not accepted, pass forebay.Resize.CPU (got 'cpu')`

Option arguments are members of enums, never strings (`forebay.Shuffle.GLOBAL`, `forebay.Resize.CPU`, `forebay.Jpeg.GPU`,
...), and the error names the argument and a valid member. `Plan(shuffle='window')` says
`strings are not accepted, expected forebay.Shuffle.GLOBAL, forebay.Shuffle.NONE, forebay.Runs, forebay.Blocks`. The members of
each are in the [options reference](../reference/options.md).

### `ValueError: stream 0 is ambiguous: pass 1 for the legacy default stream, 2 for the per-thread one, or a CUstream handle`

`GpuTensor.export(stream)` and `__dlpack__(stream=)` take a CUDA stream handle, where `0` could mean either
default stream (the same rule DLPack has). Pass `1` or `2`, or `torch.cuda.current_stream().cuda_stream`
([Raw pointers and streams](../guides/dlpack.md)).

### `RuntimeError: tensor already exported`

A `GpuTensor` (the arrays of `.to_dlpack()`) is handed over once: to one DLPack consumer or one `export()`.
Convert each batch array once (`x = torch.from_dlpack(batch["image"])`) and use `x`. After the handover
the consumer owns the buffer, and forebay gets it back when the consumer drops it. For arrays you want
to read twice, use `.to_torch()` or `.to_numpy()`.

### The loop stops after a few steps, and 30 s later: `the training loop has held all N output batch buffers for 30 s`

```text
forebay: the training loop has held all 4 output batch buffers for 30 s; if it keeps batches (e.g. a list of tensors), clone what you keep or raise max_batches_out
```

The lane writes each batch into a pooled buffer and cannot reuse a buffer you still hold. A loop that appends
`batch["image"]` to a list, a replay buffer or a logger keeps the pool's buffers, and when it holds all of
them the lane has none to write into. `.clone()` what you keep, or raise `max_batches_out` by that number
([Memory and caching](../concepts/memory.md#what-holding-batches-costs)). A stage's own output (after
`.augment`, `.map`) is not pooled, so keeping those does not stall.

A different 30 s message, `forebay image lane: waited 30 s for step N: IO has dispatched steps < M ...`, is a
read or decode that is not finishing: the line also prints the read arena's state and the IO scheduler's.
It usually means a slow or hung store (`pipe.stats()["io"]` shows retries and latency) or a read arena too small for the
batch (`forebay.tuning.Image(read_arena_mb=)`).

### Relative file paths in `index_table` / `index_files`

Relative paths in the rows you pass resolve against the dataset (the first argument), not the current
directory: indexing `data/images/cat/001.jpg` into `data/train_ds` looks for
`data/train_ds/data/images/cat/001.jpg`. Pass absolute paths (`os.path.abspath`) or URIs when the files live
elsewhere, as the [training example](../examples/train.md) does.

### `RuntimeError: forebay: Pipeline.image(resize=forebay.Resize.GPU) needs a CUDA device, and this pipeline runs on the CPU ...`

A GPU-only option on a pipeline that runs on the CPU (`to_numpy()`, `to_torch("cpu")`, or no `to_*()`
call) raises, naming the option and the way out; forebay never falls back silently. The same message form
covers `jpeg=GPU` / `HARDWARE`, `decompress=forebay.Decompress.GPU`, NVDEC and hybrid video decode, and
`gpu_pool_mb`. Drop the option, use its `AUTO` / `CPU` value, or pick a GPU. If you hit it on a machine
with a GPU, you forgot `to_torch("cuda")`.

### `RuntimeError: forebay: the KernelStage stage runs on a CUDA device only so far; the CPU path ... runs .map / .text stages`

[`Pipeline.kernel`][forebay.Pipeline.kernel] runs Triton kernels, which need a GPU. On the CPU use `.map(fn)`
with NumPy or torch CPU ops ([Custom kernels and .map](../guides/kernels.md)).

### `RuntimeError: manifest .../_forebay: io: No such file or directory`

The `Dataset` path has no manifest. `Dataset(...)` reads nothing when constructed, so the error appears at the
first iteration. Index the data first ([Getting data in](../guides/ingest.md)); for remote data check the
URI and credentials.

### `ValueError: global batch 10 is not divisible by data-parallel size 4`

`Plan(batch=)` is the global batch; each rank reads `batch // size`
([Multi-GPU](../guides/multi-gpu.md)). `Plan(rank=(size, r))` does not check that `r < size`; that is yours.

## Determinism and resume

### Is a run reproducible?

The plan (which rows, in which order) is a pure function of the dataset, seed, shuffle and sampling spec, and
the per-sample augmentation draws are a function of the seed and the sample's position. They do not depend on
threads, the number of GPUs, timing, or whether the run was resumed. Not covered: your model's own
non-determinism, and GPU decode / resize kernels against the CPU ones (within a few levels of each other,
[Where batches go](../getting-started/outputs.md#without-a-gpu)). Two stages depend on the batch's
composition and are reproducible but not invariant to the number of ranks: `Mosaic` and `Mixup` in `BATCH`
mode ([Augmentation](../guides/augment.md#determinism)).

### How do I resume mid-epoch?

Save `pipe.state_dict()` with the model checkpoint and call `pipe.load_state_dict(state)` on a new pipeline;
or `pipe.iter(start_step=n)`. The state names the next step. It works on a different number of GPUs
([Dataset, Plan, Pipeline](../concepts/model.md#exact-resume)); the
[training example](../examples/train.md) resumes mid-epoch and checks the batches. Remember that every
iteration of a pipeline object starts at its resume point, not where the last one stopped.

### Why do I get the same batches every run?

By design: the seed is `Plan(seed=)`, 0 by default. Change it per run for different data orders.

## Performance

### Why is my loader slow?

Start with [`pipe.explain()`][forebay.Pipeline.explain] after a few hundred samples: it says whether the loop
waited on the loader (`loader-bound`) or not (`training-bound`), what the loader spent its time on, and what
to change. [`pipe.ceiling(step)`][forebay.Pipeline.ceiling] measures the speed no loader change can pass.
Then [Tuning](../concepts/tuning.md) (`forebay.tune`), [baking](../concepts/bake.md) the data at the training
resolution, or the [shuffle](../concepts/shuffle.md) for storage with high latency. The
[performance page](../concepts/performance.md) walks through them in order. Warm the page cache before
measuring ([Memory and caching](../concepts/memory.md#the-page-cache)).

### Does `lookahead` / `threads` / `max_batches_out` fix it?

Rarely. `threads` defaults to the machine's cores and `lookahead` to 4; `forebay.tune` measures them and the
rest of the IO knobs for your pipeline and machine. `max_batches_out` is about memory, not speed.

## Other libraries

### PyTorch Lightning / Accelerate / a `DataLoader` API

A forebay pipeline is not a `torch.utils.data.DataLoader`: it iterates `(step, batch)` with `batch` a dict, it
already puts the batch on the GPU, and it shards by `Plan(rank=)`. In a custom loop that is a one-line change
(`for step, batch in pipe`). For a framework that wants an iterable of batches, wrap it:
`(batch for _, batch in pipe.epoch(e))` per epoch, with the sharding left to forebay (do not also hand it
to a `DistributedSampler`, and tell the framework not to replace the sampler or move the batch). This
combination has not been tested in this repository: check that the framework does not re-shard or copy.

### JAX, TensorFlow, CuPy

`.to_jax(device)` gives `jax.Array`s on that GPU (zero-copy). `.to_dlpack(device)` gives forebay tensors that
CuPy (`cupy.from_dlpack`), TensorFlow (`tf.experimental.dlpack.from_dlpack(t.__dlpack__(stream=s))`) or
anything else that speaks DLPack takes, once each; `export()` gives a raw pointer for PyCUDA / Numba /
C. All three need nothing but NumPy from forebay's side ([Where batches go](../getting-started/outputs.md),
[Raw pointers and streams](../guides/dlpack.md)). JAX has no CUDA stream overlap for `.map` stages; they run
inline. On a CPU-only machine use `.to_numpy()`.

## Customising

### How do I use my own Python transform?

Three levels ([Custom kernels and .map](../guides/kernels.md)): [`.map(fn)`][forebay.Pipeline.map] calls
`fn(batch) -> batch` on every batch, on the GPU tensors (queue only GPU work, no `.item()`, to overlap with the
training step); [`.python(fn)`][forebay.Pipeline.python] is a lane that calls `fn(sample)` on each row in
threads, for formats forebay does not decode (OpenCV, `pydicom`), with forebay's planning, IO and resume;
and [`.kernel(...)`][forebay.Pipeline.kernel] runs your own Triton kernel, fastest, GPU only. Python stages
hold the GIL, so batch-level torch is fine and per-sample Python loops inside a `.map` are not.

### Can I add a column / label from my own table?

`batch["row"]` is the dataset row of each sample: index your own side table with it. Columns of the dataset
itself come with `Pipeline.fields(...)` ([Dataset, Plan, Pipeline](../concepts/model.md#what-a-batch-contains)).

## Debugging a batch

- **What will it read?** [`pipe.plan_view(steps=)`][forebay.Pipeline.plan_view] lists the rows, labels,
  bytes and requests of each step with no GPU and no IO; query it with SQL
  ([Querying the plan](../guides/plan-view.md)). `pipe.check()` finds specs the data cannot meet before the
  first read.
- **Why was a sample skipped or replaced?** `forebay.debug(log=True)` prints the reason for each; `batch["failures"]`
  and `batch["skipped"]` count them; `max_failures=` / `max_failure_rate=` on the output stop a run that eats bad
  data. `forebay.debug(no_skip=True)` and `verify=True` are for video decode problems.
- **Where does the time go?** `with forebay.trace("run.json"):` records per-item decode, the lanes' waits and your
  step as a Chrome trace (open it in ui.perfetto.dev); under Nsight Systems the same spans are NVTX ranges
  ([Explain and check](../concepts/explain.md#trace-and-debug)).
- **What did my augmentation do to a sample?** `forebay.augment.params(ops, seed, positions, H, W)` returns the
  draws (crop box, jitter factors, ...) for any positions ([Augmentation](../guides/augment.md#determinism)).

## Still stuck

State what `pipe.explain()` and `pipe.stats()` print, the forebay version (`forebay.__version__`), the
driver (`nvidia-smi`) and whether the same pipeline runs with `.to_numpy()`; they separate a data problem from
a GPU problem in most cases.
