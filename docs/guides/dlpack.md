# Raw pointers and streams

[Where batches go](../getting-started/outputs.md) shows two ways to take a `GpuTensor` from
`.to_dlpack()`. `cupy.from_dlpack(t)` works for any DLPack consumer, and `t.export(stream)` gives a raw
device pointer. This page is the contract behind both: who waits for whom, when a buffer comes back, and
what goes wrong when the rule is broken. It matters as soon as you write your own kernels, use a library
without DLPack support, or call C. All examples use CuPy, which is installed with the docs' environment, and
they run as written.

## The model: a ready event and a stream

forebay writes every tensor it produces on one of its own CUDA streams, and then records a **ready event**
on that stream. This holds for a source's batch, for an executor's output such as `.transform` or `.kernel`, and
for a decoded frame. Taking a tensor out of forebay is a single, once-only act: you hand it to a consumer on
a stream you name.

1. **In:** forebay calls `cuStreamWaitEvent(your_stream, ready)`. Work that you queue on your stream
   afterwards runs after forebay's writes. This is a wait on the device, so the CPU does not block and
   nothing is synchronised.
2. **Out:** when you let go, forebay records an event **on your stream** and returns the buffer to its
   pool. You let go when the `with` block ends, when you call `release()`, or when your DLPack consumer's
   deleter runs. The pool's next writer waits for that event, so the buffer is reused only after the work
   you queued on that stream *up to that moment*.

This leads to one rule: **queue every use of the memory on the stream you handed over, and let go only
after you have queued the last one.** You do not need to synchronise the CPU for correctness. You only need
to synchronise to look at results on the host.

After the hand-over, the `GpuTensor` is spent, and its other methods raise
`RuntimeError("tensor already exported")`.

## DLPack: the `stream` argument

Consumers call `t.__dlpack__(stream=...)` themselves. `cupy.from_dlpack(t)`, `torch.from_dlpack(t)` and
`jax.dlpack.from_dlpack(t)` all pass their current stream. The values are:

| `stream` | meaning |
|---|---|
| `1` | the legacy default stream (`cudaStreamLegacy`, `CUstream` 0) |
| `2` | the per-thread default stream |
| any other positive int | a `CUstream` handle |
| `None` or `-1` | no wait, and no event on the way out: you synchronise yourself, and the buffer may be reused as soon as the capsule is dropped |

`copy=True` raises `ValueError`, because forebay exports without copying. `max_version` and `dl_device` are
accepted and ignored. The tensor is `kDLCUDA` on its device ordinal. It is row-major unless `t.strides`
says otherwise; `None` means contiguous, and strides are counted in elements.

`__dlpack__` validates the stream in the same way as `export()`. `0` and negative values other than `-1`
raise `ValueError` before the tensor is handed over. Consumer libraries pass a valid handle, so this matters
only when you call `__dlpack__` yourself; use one of the values above.

## Raw pointers: `export` and `DeviceView`

`t.export(stream)` is the same hand-over, for consumers that want a device address. The stream is `1`, `2`
or a `CUstream`, and `0` and negative values raise `ValueError`. It returns a
[`DeviceView`][forebay._forebay.DeviceView]:

| attribute | |
|---|---|
| `ptr` | the device address of the first element, as an int; raises `RuntimeError` once released |
| `shape`, `dtype`, `device` | the same as the tensor's |
| `strides` | in **elements**; `None` means contiguous |
| `nbytes` | the bytes from the first element to one past the last one the strides reach (the element bytes when contiguous) |
| `stream` | the stream you gave to `export` |
| `released` | whether the memory has gone back |
| `__cuda_array_interface__` | version 3: `data`, `shape`, `typestr`, `strides` in **bytes** (or `None`), and `stream` |

```python
--8<-- "snippets/dlpack_streams.py"
```

```text
GpuTensor(uint8 [16, 3, 64, 64] on cuda:0) | device (2, 0) | strides None | nbytes 196608
CuPy's null stream is 0 - pass 1 for it:
  ValueError: stream 0 is ambiguous: pass 1 for the legacy default stream, 2 for the per-thread one, or a CUstream handle
view: uint8 [16, 3, 64, 64] strides None nbytes 196608 device 0 | ptr is an int: True | export stream is ours: True
CAI: {'version': 3, 'typestr': '|u1', 'shape': (16, 3, 64, 64), 'strides': None} | stream is ours: True
released: True | mean: 167.68
RuntimeError: DeviceView already released
RuntimeError: tensor already exported
ValueError: bfloat16 has no __cuda_array_interface__ typestr: use DLPack (GpuTensor.__dlpack__)
```

Use a view as a `with` block. Leaving the block calls `release()`, which is idempotent and also runs when
the view is garbage collected. A view you forget therefore keeps its buffer out of forebay's pool until it
is collected.

Numba, CuPy and PyCUDA read `__cuda_array_interface__`. Its `stream` entry tells a consumer on another
stream to synchronise with the export stream. `bfloat16` has no typestr in that interface, so a bf16 tensor
must go through DLPack. A `GpuTensor` is a device tensor, not an array; to copy it to the host, use
`copy_to_host` (below).

## A kernel on a raw pointer

When a library wants a bare address, the pointer and the stream handle are all it needs. The example below
first launches a CuPy `RawKernel` that takes a `const unsigned char*`. It then makes a plain `ctypes` call
into the driver API with the same two values. The device's primary context is current in this thread
because CuPy made it so, and forebay, torch and CuPy all use the primary context.

```python
--8<-- "snippets/dlpack_rawkernel.py"
```

```text
driver call returned 0 | kernel counted 148195 | host copy counts 148195
```

The launch and the copy are both queued on the export stream, so both run after forebay wrote the batch and
before the buffer goes back. The wait at the end is `forebay._forebay.cuda_synchronize(device)`. It waits,
with the GIL released, for all the work queued on that device, across the primary context and every
stream. It exists for callers without an array library; for a single stream, `stream.synchronize()` is
enough.

## Letting go: release ordering

The buffer returns to forebay's pool after the work queued so far on the **export stream**. The release
does not cover work on any other stream, or work you queue on the export stream *after* you released. With
two streams, make the export stream wait for the other one before the block ends:

```python
--8<-- "snippets/dlpack_release.py"
```

```text
two streams: sum 32967846
right after release the stale pointer still reads batch 0: True
after a few more batches it reads something else: the buffer was reused
```

The second half shows the pitfall to avoid. A raw pointer kept past `release()` stays a valid-looking
address. It reads fine for a while, and then silently shows another batch, because the pool has reused the
buffer. The `RuntimeError` on `view.ptr` guards code that goes through the view, but nothing guards an
address you copied out. The same holds for DLPack: a CuPy or torch array made with `from_dlpack` owns the
buffer until it is dropped, and dropping it is the release.

## Other operations

- **`reinterpret(dtype, shape)`** gives the same bytes as another dtype and shape. It works on contiguous
  tensors only, and the byte count must match. It consumes the tensor and returns a new one. If it raises
  `ValueError`, the original tensor is still usable.
- **`copy_to_host(buf)`** copies into a writable C-contiguous buffer, such as a NumPy array, of exactly
  `nbytes` bytes. It waits for the data, queues the copy on the tensor's own stream (never the default
  stream), and returns when the copy is done, with the GIL released. It consumes the tensor. `to_numpy()`
  does this for every batch array. For a strided tensor, it copies the span as laid out.

```python
--8<-- "snippets/dlpack_host.py"
```

```text
ValueError: reinterpret: [7] float32 is 28 bytes, the tensor holds 196608
GpuTensor(int32 [16, 3072] on cuda:0) 196608
copied 196608 bytes; first row of pixels: [188 190 190 190 212 203]
RuntimeError: tensor already exported
```

## Pitfalls

- **The default stream.** `1` is the *legacy* default stream. It implicitly synchronises with other
  blocking streams, but not with streams created as non-blocking. CuPy's `Stream.null.ptr` and torch's
  `default_stream().cuda_stream` are `0`, which `export` rejects, so pass `1`, or `2` for the per-thread
  default stream. A stream of your own is better.
- **Using the memory on a second stream** without making the export stream wait for it (above).
- **Passing `stream=None` or `-1` to `__dlpack__`.** This gives no wait on the way in and no event on the
  way out. You must synchronise yourself, and the buffer may be overwritten as soon as the capsule is
  dropped. Use it only for consumers that synchronise with the CPU.
- **Keeping a pointer after `release()`, or holding a view across steps.** The first is a use-after-free
  in disguise, and the second starves the pool.
- **Asynchronous errors.** A launch error in your kernel surfaces at the next synchronisation, not at the
  launch. When you debug, call `cuda_synchronize` or `stream.synchronize()`.
- **The wrong device.** `t.device` is the ordinal of the device the tensor is on. Make that device current
  in your thread before launching on its pointer, for example with `cp.cuda.Device(t.device).use()`.
- **Dropping a tensor or capsule unconsumed** returns the buffer to the pool. A consumed tensor cannot be
  consumed again.
- **Calling `cuda_synchronize` on a missing device** raises `RuntimeError` (`invalid device ordinal`).

See also [`GpuTensor`][forebay._forebay.GpuTensor] in the reference, and
[Custom kernels and .map](kernels.md) for kernels that forebay launches for you.
