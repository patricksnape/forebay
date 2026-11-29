# Where batches go

A pipeline ends in one output; everything before it is the same.

| output | batch arrays are | needs |
|---|---|---|
| `.to_torch(device)` | `torch.Tensor` on the device | torch |
| `.to_jax(device)` | `jax.Array` on the device | jax |
| `.to_dlpack(device)` | forebay `GpuTensor`s: hand them to any DLPack consumer, or export raw pointers | nothing |
| `.to_numpy()` | host `numpy.ndarray`s made on the CPU (`to_numpy(N)`: made on GPU `N`, copied back) | nothing |

All four take the same arguments besides the device: a [`forebay.Tuning`][forebay.Tuning] (`tuning=`) and
the failure limits (see [`Pipeline.to_torch`][forebay.Pipeline.to_torch]).

## Without a GPU

The same pipeline runs on the CPU, on machines without an NVIDIA driver too: deliver it with
`.to_numpy()`, `.to_torch("cpu")` or `.to_dlpack(None)` (a pipeline with no `to_*()` call is `.to_numpy()`).

```python
pipe = (forebay.Pipeline(plan)
        .image(size=224)
        .augment(forebay.HFlip(0.5), forebay.Normalize())
        .to_numpy())
for step, batch in pipe:
    ...   # batch["image"]: numpy float32 [B, 3, 224, 224]
```

The arrays view the lane's memory (no copy) and go back to the lane once you drop them.

### Available lanes

A *lane* is the part of a pipeline that touches the dataset: it reads the plan's items and decodes them into
the batch's arrays (`.image(size=224)` gives `batch["image"]`). *Stages* come after it and transform the whole
batch (`.augment(...)`) ([Lanes, stages and outputs](../concepts/model.md#lanes-stages-and-outputs)).

Every lane and built-in stage runs without a GPU. What each does, and how its CPU output compares with the
GPU's (in 8-bit pixel levels):

<div class="fb-cards" markdown>

<div class="fb-card" markdown>
**[`.image`][forebay.Pipeline.image]** <span class="fb-badge">vs GPU: ≤ a few levels</span>

Decodes JPEG / PNG, [crops](../guides/images.md#crop-modes) (`crop=`) and resizes to `size=`; or fits
inside it with black bars (`letterbox=True`), or picks a size per batch by aspect ratio
([`buckets=`](../guides/images.md#aspect-buckets)). Identical to `resize=forebay.Resize.CPU`.
</div>

<div class="fb-card" markdown>
**[`.video`][forebay.Pipeline.video]** <span class="fb-badge">vs GPU: ≤ 1 level</span>

Decodes H.264, HEVC and AV1 clips ([`decode=`](../guides/video.md#decode-paths)), converts them to RGB and
resizes to `size=`.
</div>

<div class="fb-card" markdown>
**[`.audio`][forebay.Pipeline.audio]** <span class="fb-badge fb-same">vs GPU: identical</span>

Decodes, mixes the channels into one (`mono=True`) and resamples to `rate=` Hz.
</div>

<div class="fb-card" markdown>
**[`.tensor`][forebay.Pipeline.tensor]** <span class="fb-badge fb-same">vs GPU: identical</span>

Streams precomputed tensors (latents, embeddings) straight into the batch.
</div>

<div class="fb-card" markdown>
**[`.patches`][forebay.Pipeline.patches]** <span class="fb-badge fb-same">vs GPU: identical</span>

Decompresses 3D volumes' [chunks](../guides/ingest.md#volumes) and assembles each
[patch](../guides/augment.md#patches-3d).
</div>

<div class="fb-card" markdown>
**Built-in stages** <span class="fb-badge fb-same">vs GPU: integers identical</span>

[`.augment`][forebay.Pipeline.augment], [`.geometric`][forebay.Pipeline.geometric],
[`.mixup`][forebay.Pipeline.mixup], [`.mosaic`][forebay.Pipeline.mosaic],
[`.heatmaps`][forebay.Pipeline.heatmaps]: Rust over all cores with
[the GPU's random draws](../guides/augment.md#determinism). Float outputs within rounding.
</div>

</div>

[`.map`][forebay.Pipeline.map], [`.text`][forebay.Pipeline.text] and [`.offsets`][forebay.Pipeline.offsets]
run on the CPU either way.

`decode=` ([`forebay.VideoDecode`][forebay.options.VideoDecode]) and `resize=` ([`forebay.Resize`][forebay.options.Resize]) default to `AUTO`, which picks the CPU path here and the GPU path on a GPU, so the
same code runs in both places. [`pipe.explain()`][forebay.Pipeline.explain] says the pipeline ran on the CPU and what its lanes would use
on a GPU.

### Threads

| setting | runs | default |
|---|---|---|
| [`forebay.tuning.Loader(threads=)`][forebay.tuning.Loader] | the lanes' decode threads | the process's cores |
| [`forebay.tuning.Stages(threads=)`][forebay.tuning.Stages] | the built-in stages ([`.augment`][forebay.Pipeline.augment] ...) | the process's cores |

### What needs a GPU

These raise `RuntimeError` naming the option on a CPU pipeline; nothing falls back silently:

- your own Triton kernels ([`.kernel`][forebay.Pipeline.kernel]);
- `resize=`[`forebay.Resize.GPU`][forebay.options.Resize], `jpeg=`[`forebay.Jpeg.GPU` / `HARDWARE`][forebay.options.Jpeg], `decompress=`[`forebay.Decompress.GPU`][forebay.options.Decompress];
- NVDEC: `decode=`[`forebay.VideoDecode.NVDEC` / `HYBRID`][forebay.options.VideoDecode];
- the GPU decoded pools: [`forebay.tuning.Image(gpu_pool_mb=)`][forebay.tuning.Image], [`forebay.tuning.Video(gpu_pool_mb=)`][forebay.tuning.Video].

## PyTorch

```python
--8<-- "snippets/outputs_torch.py"
```

```text
torch.float32 (16, 3, 128, 128) cuda:0 | torch.int64 (16,)
step 3: loss 1.155
```

Batch tensors are on the device and ready on your current stream: when the loop receives a batch, that
stream waits for forebay's writes on the GPU (an event, no host sync), so the training step needs no
stream code. Label columns (`label`) come along as tensors on the same device; the bookkeeping (`row`,
`position`, `epoch`) as Python lists. Work you
put on a stream of your own must wait for the current one first
(`my_stream.wait_stream(torch.cuda.current_stream())`). `to_torch("cpu")` delivers CPU tensors instead
([Without a GPU](#without-a-gpu)); `to_torch([0, 1])` one batch per device
([Multi-GPU](../guides/multi-gpu.md#one-process-several-gpus)).

## JAX

```python
--8<-- "snippets/outputs_jax.py"
```

```text
True float32 (16, 3, 128, 128) {CudaDevice(id=0)} | int32 (16,)
step 3: channel means [0.13, 0.24, 0.49]
```

Batches are `jax.Array`s on `jax.devices("gpu")[N]`, handed over zero-copy through DLPack, and jitted
functions take them as they are. JAX orders its own work after forebay's writes, so there is no stream to
manage. No PyTorch is needed. Map stages run inline here, since JAX has no user streams to overlap them on.

## Any DLPack consumer

```python
--8<-- "snippets/outputs_dlpack.py"
```

```text
GpuTensor(uint8 [16, 3, 128, 128] on cuda:0)
ndarray uint8 (16, 3, 128, 128) 116.80085881551106
```

A `GpuTensor` is consumed once by `__dlpack__` (CuPy, PyTorch, TensorFlow and JAX all call it). The
consumer passes its stream; forebay makes that stream wait for the batch and returns the buffer to
its pool only after work queued on it so far. Per-sample columns stay as NumPy arrays. NumPy reads host
memory only, so `np.from_dlpack` refuses a `GpuTensor` (`BufferError`): use `.to_numpy()` for host arrays.

## Raw pointers: PyCUDA, Numba, C

```python
--8<-- "snippets/outputs_export.py"
```

```text
0x321000000 [16, 3, 128, 128] None uint8 786432
91855933
```

`export(stream)` returns a [`DeviceView`][forebay._forebay.DeviceView]: the device pointer and the
array's layout, plus `__cuda_array_interface__` for libraries that read it. The one rule: **queue every use
of the memory on `stream`**, and don't touch the pointer after the block ends.

`stream` is a `CUstream` handle; `1` means the legacy default stream and `2` the per-thread default
stream. `0` is rejected as ambiguous (as in DLPack).

**What the stream is for.** forebay writes the batch on its own streams, asynchronously. `export` makes
`stream` wait for those writes, and the end of the block lets forebay reuse the buffer once the work
queued on `stream` so far is done. Work on any other stream is ordered by neither, and nothing raises if
you get it wrong:

- **On the way in**, a kernel on another stream can run before forebay finishes writing, and reads part of
  this batch and part of an earlier one.
- **On the way out**, the buffer can go back to the pool while that kernel still reads it, and the next
  batch overwrites it underneath.

Either way the result is silently wrong data. If your code has no stream of its own (a C library that
launches on the default stream), pass `1`: the legacy default stream is then the one that waits, and the
one forebay waits on. It does not order work on streams created `non_blocking`. Otherwise, make `stream`
wait for your other streams before the block ends. [Raw pointers and streams](../guides/dlpack.md) covers
both, with examples.

## NumPy

```python
--8<-- "snippets/outputs_numpy.py"
```

```text
ndarray uint8 (16, 3, 128, 128) [0 0 0 0]
```

Every batch array is copied to the host after all stages (on forebay's own stream, never the default
stream). Use it to inspect data or feed CPU consumers; decoding still happens on the GPU.

!!! note "Without an array library"
    forebay's own stages (augment, geometric, Mixup, Mosaic, custom kernels) work under `to_dlpack`
    and `to_numpy`; your [`.map`][forebay.Pipeline.map] functions receive `GpuTensor`s (or NumPy
    arrays). `patches(intensity=)` and `Pipeline.ceiling` need an array library and raise a clear
    error otherwise.
