# Where batches go

A pipeline ends in one output; everything before it is the same.

| output | batch arrays are | needs |
|---|---|---|
| `.to_torch(device)` | `torch.Tensor` on the device | torch |
| `.to_jax(device)` | `jax.Array` on the device | jax |
| `.to_dlpack(device)` | forebay `GpuTensor`s: hand them to any DLPack consumer, or export raw pointers | nothing |
| `.to_numpy()` | host `numpy.ndarray`s made on the CPU (`to_numpy(N)`: made on GPU `N`, copied back) | nothing |

All four take the same runtime arguments (`threads`, `lookahead`, `tuning`, failure limits; see
[`Pipeline.to_torch`][forebay.Pipeline.to_torch]).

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

### What runs on the CPU, and how close it is to the GPU

| part | on the CPU | compared with the GPU |
|---|---|---|
| `.image` | decode, crop, resize; letterboxes, aspect buckets, `SHORT_EDGE` canvases | identical to `resize=forebay.Resize.CPU`; within a few levels of the GPU resize kernel (under one on average) |
| `.video` | libavcodec / dav1d decode of H.264, HEVC, AV1; colour conversion and resize | at most one level, on a few pixels |
| `.audio` | decode, downmix, resample | identical |
| `.tensor` | streamed into the batch | identical |
| `.patches` | chunks decompressed and assembled | identical |
| `.augment`, `.geometric`, `.mixup`, `.mosaic`, `.heatmaps` | Rust, over all cores, with the GPU's random draws | integer outputs identical; float within rounding ([Augmentation on the CPU](../guides/augment.md#on-the-cpu)) |
| `.map`, `.text`, `.offsets` | on the CPU either way | identical |

`decode=` and `resize=` default to `AUTO`, which picks the CPU path here and the GPU path on a GPU, so the
same code runs in both places. `pipe.explain()` says the pipeline ran on the CPU and what its lanes would use
on a GPU.

### Threads

| setting | runs | default |
|---|---|---|
| `threads` (`to_numpy(threads=)`, `forebay.Tuning(threads=)`) | the lanes' decode threads | the process's cores |
| `forebay.Tuning(stage_threads=)` | the built-in stages (`.augment` ...) | the process's cores |

### What needs a GPU

These raise `RuntimeError` naming the option on a CPU pipeline; nothing falls back silently:

- your own Triton kernels (`.kernel`);
- `resize=forebay.Resize.GPU`, `jpeg=forebay.Jpeg.GPU` / `HARDWARE`, `decompress=forebay.Decompress.GPU`;
- NVDEC: `decode=forebay.VideoDecode.NVDEC` / `HYBRID`;
- the GPU decoded pools: `Window(gpu_pool_mb=)`, `Tuning(gpu_pool_mb=)`.

## PyTorch and JAX

Batch tensors are on the device and ready on your current stream. Small per-sample columns (`label`,
`row`) come along as tensors of the same library.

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

`export(stream)` returns a [`DeviceView`][forebay._forebay.DeviceView]: `ptr`, `shape`, `strides`
(in elements; `None` is C-contiguous), `dtype`, `nbytes`, and `__cuda_array_interface__` (v3) for
libraries that read it. The one rule: **queue every use of the memory on `stream`**, and don't touch
`ptr` after the block ends. See [Raw pointers and streams](../guides/dlpack.md).

`stream` is a `CUstream` handle; `1` means the legacy default stream and `2` the per-thread default
stream. `0` is rejected as ambiguous (as in DLPack).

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
