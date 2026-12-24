# FAQ and troubleshooting

If a run fails, start with the last line of the exception. Search this page
for a few words from the message, such as `tensor already exported`.

| What happened? | Where to start |
|---|---|
| Forebay cannot see the GPU or a decoder. | [Check the installation](#install) |
| The first batch never arrives. | [Check the paths, device and batch size](#common-errors) |
| The order changed after a restart. | [Check the plan and checkpoint](#determinism-and-resume) |
| The loader seems slow. | [Measure how long training waits](#performance) |
| A batch contains unexpected samples. | [Inspect the rows and failures](#debugging-a-batch) |

## Install

Run `forebay info` in the same environment as your training job. In Python,
use `print(forebay.capabilities())`. The report lists visible GPUs, available
decoders and any problems loading optional libraries.

### Forebay cannot find the NVIDIA driver { #runtimeerror-no-nvidia-driver-found-libcudaso1-could-not-be-loaded }

If you see `no NVIDIA driver found` or `NVIDIA driver: no`, run `nvidia-smi`
in the same shell. In a container, check that the GPU and driver are visible
inside it. If the host also fails to find the GPU, check the driver installation.

To continue on the CPU, use `.to_numpy()`, `.to_torch("cpu")` or
`.to_dlpack(None)` and remove any GPU-only options. See
[Without a GPU](../getting-started/outputs.md#without-a-gpu).

### Should I install the CUDA 12 or CUDA 13 extra? { #which-driver-cuda-12-or-13 }

Choose the extra your driver supports in the [installation guide](../getting-started/install.md).
Forebay supports GPUs with compute capability 7.5 or later.
The driver compiles the built-in kernels on first use and caches them.
You can run the CPU examples with the base package alone.

### Forebay cannot find nvJPEG or nvCOMP { #nvjpeg-or-nvcomp-not-found }

| Message | What to do |
|---|---|
| `nvJPEG not found` | Install the matching `cu12` or `cu13` extra for GPU JPEG decoding, or use the default `forebay.Jpeg.CPU`. |
| `needs nvCOMP` | Install the matching extra for `forebay.Decompress.GPU`, or use `forebay.Decompress.AUTO` to allow CPU decompression. |

A CUDA build of PyTorch or JAX may already provide nvJPEG. Check the
[GPU requirements](../getting-started/install.md#gpu-requirements) and run
`forebay info` again after installation.

### Do I need to build from source? { #building-from-source }

Use a wheel if your [platform](../getting-started/install.md#supported-platforms)
is listed. To build a modified copy of Forebay, follow the
[build instructions](../development/building.md) for the release container
or your own machine.

### Can I use Forebay on macOS? { #macos }

Yes, on Apple silicon. Use `.to_numpy()` or `.to_torch("cpu")` for CPU output.

## Common errors

### Forebay cannot find a file listed in a table { #relative-file-paths-in-indextable-indexfiles }

`index.table` and `index.files` resolve relative paths from the working
directory. If your CSV file lists paths relative to its own directory,
pass that directory as `root_dir`. For example, if `cat/001.jpg` means
`data/images/cat/001.jpg`, use `root_dir="data/images"`.

### The directory has no Forebay manifest { #runtimeerror-has-no-forebay-manifest }

If you see `has no forebay manifest`, check which directory you passed to
`forebay.Dataset`. After [indexing files](../guides/ingest.md), open the
directory where you wrote the index. A missing local directory raises
`FileNotFoundError`. For remote storage, check the URI and credentials.

### An option says “strings are not accepted” { #typeerror-imageresize_on-strings-are-not-accepted-pass-forebayresizeoncpu-got-cpu }

Use the value suggested in the message. For example, change
`resize_on="cpu"` to `resize_on=forebay.ResizeOn.CPU`. The
[options reference](../reference/options.md) lists the choices for each argument.

### A source needs a CUDA device { #runtimeerror-forebay-imageresize_onforebayresizeongpu-needs-a-cuda-device-and-this-pipeline-runs-on-the-cpu }

Check the end of the pipeline. Both `.to_numpy()` and `.to_torch("cpu")`
run on the CPU. This is also the default if you omit the output method.
An explicit GPU option
such as `resize_on=forebay.ResizeOn.GPU` then raises an error.

Remove that option to use the default, or select an appropriate CPU
setting. To run on a GPU, choose a CUDA output such as `.to_torch("cuda:0")`
on a machine where `forebay.gpu_available()` returns `True`.

### A custom kernel fails on the CPU { #runtimeerror-forebay-the-kernelstage-stage-runs-on-a-cuda-device-only-so-far-the-cpu-path-runs-map-stages-and-forebaytext-sources }

The message `KernelStage stage runs on a CUDA device only` refers to
[`Pipeline.kernel`][forebay.Pipeline.kernel]. For a CPU pipeline, write
the transform with NumPy or PyTorch and call it with
[`.map`](../guides/kernels.md).

### The global batch size is not divisible by the world size { #valueerror-global_batch_size-10-is-not-divisible-by-world_size-4 }

A global batch of 10 cannot split evenly over four ranks. Choose 8 for
two samples per rank or 12 for three. For four ranks, set `world_size=4`
and give each process a different `rank` from 0 to 3.
See [Multi-GPU](../guides/multi-gpu.md).

### A video decoder fails at startup

Read the cause in the worker startup exception. If the GPU ran out of
memory before the first batch, try fewer clips per batch or smaller clips.
You can also use `forebay.VideoDecode.CPU` and keep a CUDA output for the
model. The [TalkVerse example](../examples/s2v_talkverse.md) compares
memory use across decoders.

### The image loader has waited 30 seconds for a step { #the-loop-stops-and-30-s-later-forebay-image-engine-waited-30-s-for-step-n }

The message `waited 30 s for step` includes the state of the read buffer
and the IO scheduler. Check `pipe.stats()["io"]` for retries and high
latency. If the store responds promptly, try a smaller batch. If that
helps, check whether the read buffer is large enough for a full batch.
`forebay.tuning.IO(read_arena_mb=...)` sets its size.

### A CUDA stream is ambiguous { #valueerror-stream-0-is-ambiguous-pass-1-for-the-legacy-default-stream-2-for-the-per-thread-one-or-a-custream-handle }

`stream 0 is ambiguous` means Forebay cannot tell which default stream
you meant. For `export` or `__dlpack__`, pass `1` for the legacy default
stream, `2` for the per-thread default stream or a nonzero handle for
your own stream. A framework's current stream handle can itself be zero.
When possible, let the [DLPack consumer](../guides/dlpack.md) supply the stream.

### A tensor has already been exported { #runtimeerror-tensor-already-exported }

`tensor already exported` means a second consumer tried to take ownership
of the same `GpuTensor`. Convert it once with
`x = torch.from_dlpack(batch["image"])` and reuse `x`. The same rule
applies to `export()`. If you only need PyTorch tensors, use `.to_torch()`.

## Determinism and resume

### Why do I get the same batches every run?

The plan's default seed is 0. To try a different shuffle, change `seed` on
`forebay.Plan`. To continue a run, keep the seed and restore the checkpoint.

### Is a run reproducible?

With the same data, plan and rank layout, Forebay reproduces the row order
and [random draws](../concepts/randomness.md). Changing the number of decode
threads leaves them unchanged. Your model has its own sources of randomness.
CPU and GPU decoders and resize operations can also produce slightly
different pixels.

When you [change the number of ranks](../guides/multi-gpu.md#world-size-invariance-and-what-runs-on-one-gpu),
`Runs` can change the order within a batch. [Mixup and Mosaic](../guides/augment.md#determinism)
can choose different partners because the local batches change.

### How do I resume mid-epoch?

1. Save `pipe.state_dict()` with the model and optimiser at the same step.
2. Rebuild the pipeline and call `pipe.load_state_dict(state)` before you
   start iterating.
3. Compare the next row IDs with an uninterrupted run, as in the
   [training example](../examples/train.md).

The state points to the next step. If you already know its number, use
`pipe.steps(start_step=n)`. Starting another iterator on the same pipeline
starts at its configured resume point. Most plans can resume on a different
number of GPUs. [Audio budgets](../guides/audio.md#budget-batching) require
the same number of ranks.

### Can I reuse an index or checkpoint after upgrading Forebay?

If Forebay reports an unsupported manifest format, keep the original
data and rebuild the index with the new release. For a primed dataset,
rerun the priming pipeline into a new directory. See
[manifest versions](../concepts/manifest.md).

Save the Forebay version and pipeline settings with each checkpoint.
If `load_state_dict` reports a plan mismatch, use the fields in the
error to reconstruct the original plan. Test the upgrade by comparing
the next batch's row IDs before switching a long run to the new release.
See [Exact resume](../concepts/model.md#exact-resume).

## Performance

### Why is my loader slow?

Run a few hundred samples through the training loop, then print
[`pipe.explain()`][forebay.Pipeline.explain]. A `training-bound` result
points to the training step. For `loader-bound`, start with the first
finding in the report. [Choosing settings](../concepts/performance.md)
walks through the checks. [`pipe.ceiling(step)`][forebay.Pipeline.ceiling]
estimates how fast your step runs with batches already available.

### Should I increase the thread count or read ahead? { #does-lookahead-threads-max_batches_out-fix-it }

`threads` defaults to the process's share of the CPU cores. `lookahead`
defaults to four batches. Increasing it can hide uneven read times but
uses more memory. `max_batches_out` limits how many finished batches
each engine holds. Use [`forebay.tune`](../concepts/tuning.md) to compare
settings on your machine, then measure again with the training step.

## Other libraries

### Can I use a pipeline with Lightning or Accelerate? { #pytorch-lightning-accelerate-a-dataloader-api }

Yes. Give Forebay the rank and world size. If the trainer shards the
data again, you can lose samples. In Lightning set
`use_distributed_sampler=False`. In Accelerate leave the pipeline out
of `accelerator.prepare`. [Training frameworks](../guides/trainers.md)
has complete examples, including checkpoint handling.

### How do I pass a batch to JAX, TensorFlow or CuPy? { #jax-tensorflow-cupy }

Use `.to_jax(device)` for JAX arrays. For CuPy and TensorFlow, choose
`.to_dlpack(device)`. CuPy accepts `cupy.from_dlpack(t)`. TensorFlow's
`tf.experimental.dlpack.from_dlpack` takes a capsule from
`t.__dlpack__(stream=s)`, where `s` identifies the consuming stream.
See [Where batches go](../getting-started/outputs.md) and
[Raw pointers and streams](../guides/dlpack.md).

## Customising

### How do I use my own Python transform?

- For a function that takes a batch and returns a batch, use
  [`.map`][forebay.Pipeline.map]. In GPU code, calls such as `.item()`
  can make the CPU wait for the device.
- To decode individual rows in Python, use [`forebay.Python`][forebay.Python].
  See [Bring your own loader](../guides/custom-loaders.md).
- For a custom Triton kernel on a GPU, see [Custom kernels](../guides/kernels.md).

### Can I add labels from my own table? { #can-i-add-a-column-label-from-my-own-table }

To look up a label in a table in dataset order, use `batch["row"]`.
To filter or sample by that label, [join the table to the dataset](../guides/annotations.md).
Add `forebay.Fields("label")` to include the label in each batch.

## Debugging a batch

### Which files will the pipeline read?

[`plan.view()`](../guides/plan-view.md) shows the rows for each step.
Use `pipe.view()` to inspect the reads for your sources. Before the first
batch, `pipe.check()` can flag settings the dataset cannot satisfy.

### Why is a row missing or repeated?

Check `batch["failures"]` and [`pipe.failed_samples()`][forebay.Pipeline.failed_samples].
By default, a failed read can cause a sample to be replaced. The
[failure report](../concepts/model.md#find-out-what-failed) gives the
row, file and reason. For a running job, set the [log level](../guides/logging.md)
to `DEBUG`. If there were no failures, check the
[epoch boundary](../concepts/model.md#epochs) and any sampling weights.

### Which crop did the model see?

[Rebuild the batch](../guides/before-training.md#from-a-loss-spike-back-to-its-samples)
from the logged step. Use `forebay.augment.params(ops, draw_keys, H, W)`
to inspect crop boxes and jitter factors for the selected draws.

### Which operation is taking the time?

Record the loop inside `with forebay.trace("run.json"):` and open the
file in [Perfetto](https://ui.perfetto.dev/). Compare decode time,
source waits and your training step. [Explain and check](../concepts/explain.md#trace-and-debug)
also covers tracing with Nsight Systems.

## Still stuck

Include the error, a small example that reproduces it, the Forebay version
and the output of `forebay info` when you report the problem. If the
pipeline starts, include `pipe.explain()` and `pipe.stats()`. For a GPU
problem, mention whether you can reproduce it on the CPU with GPU-only
settings removed.
