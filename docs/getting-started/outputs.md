# Where batches go

A pipeline ends in one output; everything before it is the same.

| output | batch arrays are | needs |
|---|---|---|
| `.to_torch(device)` | `torch.Tensor` on the device | torch |
| `.to_jax(device)` | `jax.Array` on the device | jax |
| `.to_dlpack(device)` | forebay `GpuTensor`s: hand them to any DLPack consumer, or export raw pointers | nothing |
| `.to_numpy(device)` | host `numpy.ndarray`s (decoded on the GPU, copied back) | nothing |

All four take the same runtime arguments (`threads`, `lookahead`, `tuning`, failure limits; see
[`Pipeline.to_torch`][forebay.Pipeline.to_torch]).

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
its pool only after work queued on it so far. Per-sample columns stay as NumPy arrays.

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
