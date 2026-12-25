# Where batches go

Choose an output to match the library and device you use for training.
For example, if `pipe` returns NumPy arrays, `train = pipe.to_torch("cuda:0")`
gives you a new pipeline that returns PyTorch tensors on the first GPU.
You can still use `pipe` to inspect images on the CPU.

<div class="fb-keycol" markdown>

| Output | What you get | Extra package |
|---|---|---|
| [`.to_numpy()`][forebay.Pipeline.to_numpy] | NumPy arrays in host memory | None |
| [`.to_torch(device)`][forebay.Pipeline.to_torch] | PyTorch tensors on the CPU or GPU | PyTorch |
| [`.to_jax(device)`][forebay.Pipeline.to_jax] | JAX arrays on a GPU | JAX |
| [`.to_dlpack(device)`][forebay.Pipeline.to_dlpack] | Forebay tensors for DLPack or raw pointer access | None |

</div>

All four methods accept [`forebay.Tuning`][forebay.Tuning] settings and the same
[options for handling failed reads](../concepts/model.md#samples-that-cannot-be-read).
The examples below use the [images from the first tutorial](first-pipeline.md).

## Without a GPU

The default output is `.to_numpy()`. You can also use `.to_torch("cpu")` for PyTorch
or `.to_dlpack(None)` for DLPack. Each runs the pipeline on the CPU, even on a
machine without an NVIDIA driver.

The NumPy arrays are views into the pipeline’s memory. Forebay can reuse that
memory when you release the arrays.

### Available sources

A *source* reads part of a dataset row. For example, `forebay.Image()` decodes
images into `batch["image"]`. A *stage* then transforms a whole batch.
See [Sources, stages and outputs](../concepts/model.md#sources-stages-and-outputs)
for details.

Each source and built-in stage can run on the CPU. The badges compare CPU and
GPU results. For images and video, one level is a difference of one in an 8-bit
channel value.

<div class="fb-cards" markdown>

<div class="fb-card" markdown>
**[`forebay.Image`][forebay.Image]** <span class="fb-badge">vs GPU: mean &lt; 0.01 level</span>

Decodes, crops and resizes images. The CPU and the GPU resize with the same filters, and differ only in rounding
([Images](../guides/images.md#decoding-and-resizing)). A GPU pipeline with the same CPU decoder and
CPU resizing gives the same pixels. [Images](../guides/images.md) covers crops,
letterboxing and aspect buckets.
</div>

<div class="fb-card" markdown>
**[`forebay.Video`][forebay.Video]** <span class="fb-badge">vs GPU: ≤ 1 level</span>

Decodes H.264, HEVC, AV1, VP9, VP8 and MPEG-4 Part 2 clips, converts them to RGB
and uses the same resizing algorithm as the GPU: bilinear sampling, without the
antialiasing that images get
([Video](../guides/video.md#decode-paths)).
</div>

<div class="fb-card" markdown>
**[`forebay.Audio`][forebay.Audio]** <span class="fb-badge fb-same">vs GPU: identical</span>

Decodes clips and resamples them at the rate you choose. You can also mix the channels down to mono.
</div>

<div class="fb-card" markdown>
**[`forebay.Tensor`][forebay.Tensor]** <span class="fb-badge fb-same">vs GPU: identical</span>

Streams stored tensors, such as latents or embeddings, into the batch unchanged.
</div>

<div class="fb-card" markdown>
**[`forebay.Tensor`][forebay.Tensor] with [`Patches`][forebay.Patches]** <span class="fb-badge fb-same">vs GPU: identical</span>

Decompresses the [chunks](../guides/ingest.md#volumes) of 3D volumes and assembles each
[patch](../guides/augment.md#patches-of-volumes-3d) from them.
</div>

<div class="fb-card" markdown>
**Built-in stages** <span class="fb-badge fb-same">vs GPU: integers identical</span>

[Transforms][forebay.Pipeline.transform],
[Mixup][forebay.Pipeline.mixup], [Mosaic][forebay.Pipeline.mosaic] and [heatmaps][forebay.Pipeline.heatmaps]
run in Rust across all cores, with [the same random draws](../guides/augment.md#determinism) as on the
GPU. Floating-point results can differ slightly due to rounding.
</div>

</div>

[`forebay.Text`][forebay.Text] and [`Fields(rows=)`][forebay.Fields] read text
and neighbouring rows on the CPU even in a GPU pipeline.

By default, [`forebay.VideoDecode`][forebay.options.VideoDecode] and
[`forebay.ResizeOn`][forebay.options.ResizeOn] use `AUTO`. This lets Forebay
choose how to decode video and resize images for the device you select.
[`pipe.explain()`][forebay.Pipeline.explain] reports which device the pipeline
used and which options are available on a GPU.

### Threads

Each pipeline has two thread pools. One decodes samples
([`forebay.tuning.Loader`][forebay.tuning.Loader]) and the other runs built-in stages
([`forebay.tuning.Stages`][forebay.tuning.Stages]). By default, each pool uses all
the CPU cores available to the process.

### What needs a GPU

If you explicitly request any of these options on the CPU, Forebay raises a
`RuntimeError` that names the option.

- Your own Triton kernels ([`Pipeline.kernel`][forebay.Pipeline.kernel]).
- GPU resizing ([`forebay.ResizeOn`][forebay.options.ResizeOn]), nvJPEG ([`forebay.Jpeg`][forebay.options.Jpeg])
  and GPU decompression ([`forebay.Decompress`][forebay.options.Decompress]).
- NVDEC video decode, on its own or in hybrid mode ([`forebay.VideoDecode`][forebay.options.VideoDecode]).
- GPU memory pools for decoded samples ([`forebay.tuning.Image`][forebay.tuning.Image],
  [`forebay.tuning.Video`][forebay.tuning.Video]).

## NumPy

Use `to_numpy()` to run the whole pipeline on the CPU. To inspect the results of
GPU decoding and augmentation, pass the GPU index. In this example, `to_numpy(0)`
copies each finished batch from GPU 0 to host memory on Forebay’s own CUDA stream.

```python
--8<-- "snippets/outputs_numpy.py"
```

```text
ndarray uint8 (16, 3, 128, 128) [0 0 0 0]
```

## PyTorch

This example trains a classifier on the four classes in the example dataset.

```python
--8<-- "snippets/outputs_torch.py"
```

```text
torch.float32 (16, 3, 128, 128) cuda:0 | torch.int64 (16,)
step 3: loss 1.288
```

The images and labels arrive on `cuda:0`, ready for use on the current CUDA stream.
Forebay queues a wait on that stream so the CPU can continue working.
If you use a separate stream, make it wait for the current stream first.

Metadata such as `row`, `position` and `epoch` stays on the CPU as `int64` NumPy
arrays. To get one batch per GPU, pass a [list of devices](../guides/multi-gpu.md#one-process-several-gpus)
to `to_torch`.

## JAX

`to_jax(0)` returns JAX arrays on GPU 0. Here a compiled function computes
the mean of each colour channel across the batch.

```python
--8<-- "snippets/outputs_jax.py"
```

```text
True float32 (16, 3, 128, 128) {CudaDevice(id=0)} | int32 (16,)
step 3: channel means [0.08, 0.2, 0.5]
```

Forebay passes the arrays to JAX through DLPack without copying them. JAX waits
for Forebay to finish writing the batch before it uses the arrays. You don’t need
PyTorch or any stream management code. [`.map`][forebay.Pipeline.map] functions
run when Forebay delivers the batch.

## Any DLPack consumer

Use `to_dlpack(0)` to pass GPU data directly to a library such as CuPy, PyTorch,
TensorFlow or JAX. This example uses CuPy to calculate the mean pixel value.

```python
--8<-- "snippets/outputs_dlpack.py"
```

```text
GpuTensor(uint8 [16, 3, 128, 128] on cuda:0)
ndarray uint8 (16, 3, 128, 128) 123.02792231241862
```

You can export a `GpuTensor` only once. If you need the array again, reuse the
result of `cp.from_dlpack(t)`. Forebay makes the consumer’s stream wait for the
batch and reuses the buffer only after the consumer releases it and pending work
on that stream finishes. Label columns stay in NumPy arrays on the host.

NumPy can only access host memory, so `np.from_dlpack` rejects a `GpuTensor`.
Use `.to_numpy()` to get NumPy arrays.

## Raw pointers: PyCUDA, Numba, C

If your code takes a device pointer, use `export(stream)`. It returns a
[`DeviceView`][forebay._forebay.DeviceView] with the pointer, array layout
and `__cuda_array_interface__`.

```python
--8<-- "snippets/outputs_export.py"
```

```text
0x321000000 [16, 3, 128, 128] None uint8 786432
96753095
```

!!! warning "Keep the pointer inside the block"
    Queue every operation that uses the pointer on the stream you pass to
    `export`. Stop using the pointer when the `with` block ends.

`export` makes your stream wait for Forebay to finish writing the batch. When
the block ends, Forebay can reuse the buffer as soon as the work already queued
on that stream finishes. A kernel running on another stream could read unfinished
data or see the next batch overwrite the current one. Neither mistake raises an error.

Pass a `CUstream` handle, `1` for the legacy default stream or `2` for the
per-thread default stream. Forebay rejects `0` because it’s ambiguous. Use `1` for
a C library that launches work on the legacy default stream. This doesn’t order
work on non-blocking streams.

If you use several streams, make each one wait for the export stream before
reading the batch. Make the export stream wait for the others before leaving
the block. [Raw pointers and streams](../guides/dlpack.md) shows how.

!!! note "Using Forebay without PyTorch or JAX"
    You can use the built-in stages and, on a GPU, your own Triton kernels with
    `to_dlpack` and `to_numpy`. Your [`.map`][forebay.Pipeline.map] functions receive Forebay
    tensors or NumPy arrays. Intensity scaling in [`forebay.Tensor(intensity=)`][forebay.Tensor]
    and [`Pipeline.ceiling`][forebay.Pipeline.ceiling] require an array library.
