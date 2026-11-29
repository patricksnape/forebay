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

`.to_numpy()` (also what a pipeline with no `to_*()` call delivers), `.to_torch("cpu")` and `.to_dlpack(None)`
run every lane on the CPU, and the batch is handed over in place: NumPy arrays / CPU tensors viewing the lane's
memory, which goes back to the lane once they are gone. No CUDA is touched, so this works on machines without an
NVIDIA driver.

| lane | on the CPU | compared with the GPU path |
|---|---|---|
| image (`.image`) | decode threads decode, crop, resize and lay out each `uint8 [B, 3, H, W]` batch; letterbox bars, aspect buckets, `SHORT_EDGE` canvases (`batch["image_size"]`), clips and their extras included | identical to `resize=forebay.Resize.CPU` on a GPU; within a few levels of the GPU's resize kernel (mean under one level) |
| video (`.video`) | libavcodec / dav1d threads decode H.264, HEVC and AV1 and convert + resize each frame to RGB planar `uint8 [B, T, 3, H, W]` (BT.601 / 709 / 2020, as the GPU kernel) | the GPU kernel's maths: at most one level apart, on a few pixels |
| audio (`.audio`) | decoded, downmixed and resampled as on a GPU, laid out `float32 [B, C, T]` in host memory | identical |
| tensor (`.tensor`) | chunks stream straight into the host batch | identical |
| patches (`.patches`) | CPU workers decompress the chunks and assemble the patches into the batch itself; `intensity=` scales with NumPy | identical |

forebay's augment stages run on the CPU as well: `.augment` (RandAugment included), `.geometric`, `.mixup`,
`.mosaic` and `.heatmaps` run in Rust over all cores, with the GPU stages' draws and arithmetic (uint8 and
integer outputs identical to the GPU's, float ones within float rounding; see
[Augmentation on the CPU](../guides/augment.md#on-the-cpu)).

The lanes' decode threads are `threads` (`to_numpy(threads=)` or `forebay.Tuning(threads=)`, default the
process's cores; the video lane's decoders too), and the built-in stages run on a pool of
`forebay.Tuning(stage_threads=)` threads (default the same) owned by the pipeline.

`decode=` and `resize=` default to `AUTO`: the GPU paths on a CUDA device, the CPU paths here.
`.offsets`, `.map` and `.text` stages run on the CPU too (`.offsets` gives NumPy arrays), and `pipe.explain()`
says the pipeline ran on the CPU and which GPU paths its lanes would take on a GPU. What needs a GPU raises
`RuntimeError` naming it, never falls back: user Triton kernels (`.kernel`), `resize=forebay.Resize.GPU`, `jpeg=GPU` / `HARDWARE`, `decompress=forebay.Decompress.GPU`, NVDEC
(`decode=forebay.VideoDecode.NVDEC` / `HYBRID`) and the GPU decoded pools (`Window(gpu_pool_mb=)`,
`Tuning(gpu_pool_mb=)`).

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
