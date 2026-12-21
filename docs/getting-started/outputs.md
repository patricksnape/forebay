# Where batches go

A pipeline ends in one output, which decides where its batches are delivered and as what. Everything before
it is the same whichever you pick.

<div class="fb-keycol" markdown>

| output | batch arrays | needs |
|---|---|---|
| [`.to_torch(device)`][forebay.Pipeline.to_torch] | `torch.Tensor`s on the device | PyTorch |
| [`.to_jax(device)`][forebay.Pipeline.to_jax] | `jax.Array`s on the device | JAX |
| [`.to_dlpack(device)`][forebay.Pipeline.to_dlpack] | forebay `GpuTensor`s, for any DLPack consumer or as raw pointers | nothing |
| [`.to_numpy()`][forebay.Pipeline.to_numpy] | NumPy arrays, made on the CPU, or on a GPU and copied back | nothing |

</div>

Apart from the device, all four take the same arguments: a [`forebay.Tuning`][forebay.Tuning] and the
failure limits.

## Without a GPU

The same pipeline runs on the CPU, including on machines with no NVIDIA driver. Deliver it with
`.to_numpy()`, `.to_torch("cpu")` or `.to_dlpack(None)`; a pipeline with no output call behaves like
`.to_numpy()`.

```python
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize()
    )
    .to_numpy()
)
for step, batch in pipe:
    ...  # batch["image"]: numpy float32 [B, 3, 224, 224]
```

The arrays are views of the pipeline's own memory, so nothing is copied, and the memory goes back to the
pipeline when you drop them.

### Available sources

A *source* is the part of a pipeline that reads the dataset: it decodes the piece of each row the plan names
into one of the batch's arrays, so `forebay.Image()` produces `batch["image"]`. *Stages* come after the
sources and transform whole batches ([Sources, stages and outputs](../concepts/model.md#sources-stages-and-outputs)).

Every source and every built-in stage also runs without a GPU. The badges say how close the CPU output is
to the GPU's, in 8-bit pixel levels.

<div class="fb-cards" markdown>

<div class="fb-card" markdown>
**[`forebay.Image`][forebay.Image]** <span class="fb-badge">vs GPU: ≤ a few levels</span>

Decodes JPEG and PNG, cropped and resized by the sizing transforms that open a `.transform` chain. A GPU
pipeline that resizes on the CPU gives exactly the same pixels. [Images](../guides/images.md) covers crops,
letterboxing and aspect buckets.
</div>

<div class="fb-card" markdown>
**[`forebay.Video`][forebay.Video]** <span class="fb-badge">vs GPU: ≤ 1 level</span>

Decodes H.264, HEVC, AV1, VP9, VP8 and MPEG-4 Part 2 clips, converts them to RGB and resizes them with the GPU kernel's maths
([Video](../guides/video.md#decode-paths)).
</div>

<div class="fb-card" markdown>
**[`forebay.Audio`][forebay.Audio]** <span class="fb-badge fb-same">vs GPU: identical</span>

Decodes clips, mixes them down to mono if you ask, and resamples them to the rate you choose.
</div>

<div class="fb-card" markdown>
**[`forebay.Tensor`][forebay.Tensor]** <span class="fb-badge fb-same">vs GPU: identical</span>

Streams stored tensors, such as latents or embeddings, into the batch unchanged.
</div>

<div class="fb-card" markdown>
**[`forebay.Tensor`][forebay.Tensor] under [`Boxes`][forebay.Boxes]** <span class="fb-badge fb-same">vs GPU: identical</span>

Decompresses the [chunks](../guides/ingest.md#volumes) of 3D volumes and assembles each
[box](../guides/augment.md#boxes-of-volumes-3d) from them.
</div>

<div class="fb-card" markdown>
**Built-in stages** <span class="fb-badge fb-same">vs GPU: integers identical</span>

[Transforms][forebay.Pipeline.transform],
[Mixup][forebay.Pipeline.mixup], [Mosaic][forebay.Pipeline.mosaic] and [heatmaps][forebay.Pipeline.heatmaps]
run in Rust across all cores, with [the same random draws](../guides/augment.md#determinism) as on the
GPU. Float outputs agree to rounding.
</div>

</div>

[`.map`][forebay.Pipeline.map], [`forebay.Text`][forebay.Text] and [`Fields(rows=)`][forebay.Fields] (neighbour rows)
run on the CPU in either case.

The video decoder ([`forebay.VideoDecode`][forebay.options.VideoDecode]) and the image resize
([`forebay.ResizeOn`][forebay.options.ResizeOn]) default to `AUTO`, which chooses the CPU path here and the GPU
path on a GPU, so the same code runs in both places. [`pipe.explain()`][forebay.Pipeline.explain] reports
that the pipeline ran on the CPU and what its sources would use on a GPU.

### Threads

Two pools of threads do the CPU work, and both default to the process's cores: the sources' decode threads
([`forebay.tuning.Loader`][forebay.tuning.Loader]) and the built-in stages' workers
([`forebay.tuning.Stages`][forebay.tuning.Stages]). Each pipeline has its own of both.

### What needs a GPU

A CPU pipeline raises a `RuntimeError` naming the option for each of these; nothing falls back silently.

- Your own Triton kernels ([`Pipeline.kernel`][forebay.Pipeline.kernel]).
- GPU resizing ([`forebay.ResizeOn`][forebay.options.ResizeOn]), nvJPEG ([`forebay.Jpeg`][forebay.options.Jpeg])
  and GPU decompression ([`forebay.Decompress`][forebay.options.Decompress]).
- NVDEC video decode, on its own or in hybrid mode ([`forebay.VideoDecode`][forebay.options.VideoDecode]).
- The GPU decoded pools ([`forebay.tuning.Image`][forebay.tuning.Image],
  [`forebay.tuning.Video`][forebay.tuning.Video]).

## PyTorch

```python
--8<-- "snippets/outputs_torch.py"
```

```text
torch.float32 (16, 3, 128, 128) cuda:0 | torch.int64 (16,)
step 3: loss 1.288
```

Batches arrive as tensors on the device, ready on your current CUDA stream. When the loop receives a
batch, that stream already waits for forebay's writes. The wait is an event on the GPU, not a host sync,
so the training step needs no stream code. If you run work on a stream of your own, make it wait for the
current stream first.

Label columns come as tensors on the same device. The bookkeeping columns (`row`, `position`, `epoch`)
are int64 NumPy arrays on the host. `to_torch("cpu")` delivers CPU tensors instead ([Without a GPU](#without-a-gpu)), and a
list of devices delivers one batch per device ([Multi-GPU](../guides/multi-gpu.md#one-process-several-gpus)).

## JAX

```python
--8<-- "snippets/outputs_jax.py"
```

```text
True float32 (16, 3, 128, 128) {CudaDevice(id=0)} | int32 (16,)
step 3: channel means [0.08, 0.2, 0.5]
```

Batches arrive as `jax.Array`s on the chosen GPU, handed over through DLPack without a copy, and jitted
functions take them as they are. JAX orders its own work after forebay's writes, so there is no stream to
manage, and PyTorch is not needed. Map stages run inline, because JAX has no user streams to overlap them
on.

## Any DLPack consumer

```python
--8<-- "snippets/outputs_dlpack.py"
```

```text
GpuTensor(uint8 [16, 3, 128, 128] on cuda:0)
ndarray uint8 (16, 3, 128, 128) 123.02792231241862
```

A `GpuTensor` is handed over once, to whichever library calls its `__dlpack__` first: CuPy, PyTorch,
TensorFlow and JAX all do. The consumer names its stream, forebay makes that stream wait for the batch,
and the buffer returns to forebay's pool only after the work queued on that stream before the consumer
dropped it. Label columns stay NumPy arrays.

NumPy reads only host memory, so `np.from_dlpack` refuses a `GpuTensor`. Use `.to_numpy()` for host
arrays.

## Raw pointers: PyCUDA, Numba, C

```python
--8<-- "snippets/outputs_export.py"
```

```text
0x321000000 [16, 3, 128, 128] None uint8 786432
96753095
```

`export(stream)` returns a [`DeviceView`][forebay._forebay.DeviceView]: the device pointer and the array's
layout, plus `__cuda_array_interface__` for libraries that read that. The stream is a `CUstream` handle,
or `1` for the legacy default stream and `2` for the per-thread one. `0` is rejected as ambiguous, as in
DLPack.

There is one rule: **queue every use of the memory on that stream, and stop using the pointer when the
block ends.** forebay writes the batch on its own streams, asynchronously. `export` makes your stream wait
for those writes, and the end of the block lets forebay reuse the buffer once the work queued on your
stream so far is done. Work on any other stream is ordered by neither, and nothing raises if you get it
wrong:

- **On the way in**, a kernel on another stream can run before forebay has finished writing, and read
  part of this batch and part of an earlier one.
- **On the way out**, the buffer can go back to the pool while that kernel is still reading it, and the
  next batch overwrites it underneath.

Either way the result is wrong data, silently. If your code has no stream of its own, such as a C library
that launches on the default stream, pass `1`, so the legacy default stream is the one that waits and the
one forebay waits on. That does not order streams created non-blocking. With several streams, make the
export stream wait for the others before the block ends. [Raw pointers and streams](../guides/dlpack.md)
shows both.

## NumPy

```python
--8<-- "snippets/outputs_numpy.py"
```

```text
ndarray uint8 (16, 3, 128, 128) [0 0 0 0]
```

`to_numpy(0)` decodes on GPU 0 and copies each finished batch to the host, on forebay's own stream rather
than the default one. It suits inspecting data and feeding CPU consumers while keeping the decoding on the
GPU. `to_numpy()` with no device runs the whole pipeline on the CPU ([Without a GPU](#without-a-gpu)).

!!! note "Without an array library"
    forebay's own stages and your Triton kernels work with `to_dlpack` and `to_numpy` too. Your
    [`.map`][forebay.Pipeline.map] functions then receive `GpuTensor`s or NumPy arrays. Intensity scaling
    in [`forebay.Tensor(intensity=)`][forebay.Tensor] and [`Pipeline.ceiling`][forebay.Pipeline.ceiling] need an
    array library, and say so when it is missing.
