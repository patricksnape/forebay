# Raw pointers and streams

[Where batches go](../getting-started/outputs.md) shows two ways to use a `GpuTensor` from
`.to_dlpack()`. `cupy.from_dlpack(t)` passes it to a library that knows DLPack, and
`t.export(stream)` gives you a raw address on the GPU.

GPU work runs later than the Python that queues it. So how do you know that Forebay has
finished writing the memory you read? And how does Forebay know that you have finished
reading it? This page answers both questions. You need it when you write your own kernels,
use a library without DLPack, or call C.

The examples use CuPy, which is installed with the docs' environment. They run as written.

## One rule { #the-model-a-ready-event-and-a-stream }

A CUDA *stream* is a queue of GPU work that runs in order. Different streams do not wait
for each other unless told to. An *event* is a marker in a stream that another stream can
wait for.

Forebay writes every tensor on a stream of its own, then records a **ready event** there.
This is so for the batch of a source, the output of `.transform` or `.kernel`, and a
decoded frame. You take the tensor by naming the stream you will use it on. You can do
this once per tensor.

1. **On the way in**, Forebay calls `cuStreamWaitEvent(your_stream, ready)`. Whatever you
   queue on your stream after that runs after Forebay's writes. The GPU does the waiting.
   The CPU does not block.
2. **On the way out**, Forebay records an event **on your stream** and returns the buffer
   to its pool. The next writer of the buffer waits for that event. The buffer is
   therefore reused only after the work you had queued on that stream *up to that moment*.

You let go of a tensor when the `with` block ends, when you call `release()`, or when your
DLPack library runs its deleter.

The rule that follows is short: **queue every use of the memory on the stream you handed
over, and let go only after you have queued the last one.**

You do not need to synchronise the CPU for this to be correct, only to look at results on
the host.

Once you have handed a `GpuTensor` over, it is spent. Its other methods raise
`RuntimeError("tensor already exported")`.

## Use a library that knows DLPack { #dlpack-the-stream-argument }

`cupy.from_dlpack(t)`, `torch.from_dlpack(t)` and `jax.dlpack.from_dlpack(t)` do all of
this for you. Each calls `t.__dlpack__(stream=...)` with its current stream.

If you call `__dlpack__` yourself, pass one of these.

| `stream` | Meaning |
|---|---|
| `1` | The legacy default stream (`cudaStreamLegacy`, `CUstream` 0) |
| `2` | The per-thread default stream |
| Any other positive integer | A `CUstream` handle |
| `None` or `-1` | No wait on the way in and no event on the way out. You synchronise yourself, and the buffer may be reused as soon as the capsule is dropped. |

`0` and negative values other than `-1` raise `ValueError` before the tensor is handed
over, as they do for `export()`.

The other arguments and the result behave as follows.

- `copy=True` raises `ValueError`, because Forebay exports without copying.
- `max_version` and `dl_device` are accepted and ignored.
- The tensor is `kDLCUDA`, on its device ordinal. It is row-major unless `t.strides` says
  otherwise. Strides count elements, and `None` means contiguous.

## Get a raw address { #raw-pointers-export-and-deviceview }

`t.export(stream)` hands the tensor over in the same way and returns a
[`DeviceView`][forebay._forebay.DeviceView]. The stream is `1`, `2` or a `CUstream`. `0`
and negative values raise `ValueError`.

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

A view has these attributes.

| Attribute | What it holds |
|---|---|
| `ptr` | The address of the first element on the device, as an int. Raises `RuntimeError` once released. |
| `shape`, `dtype`, `device` | The same as the tensor's |
| `strides` | Strides in **elements**. `None` means contiguous. |
| `nbytes` | The bytes from the first element to one past the last that the strides reach. For a contiguous tensor, this is the size of its elements. |
| `stream` | The stream you gave to `export` |
| `released` | Whether the memory has gone back |
| `__cuda_array_interface__` | Version 3: `data`, `shape`, `typestr`, `strides` in **bytes** (or `None`), and `stream` |

Use the view in a `with` block, which calls `release()` at the end. You can call
`release()` more than once. It also runs when the view is garbage collected, so a view you
forget keeps its buffer out of Forebay's pool until then.

Numba, CuPy and PyCUDA read `__cuda_array_interface__`. Its `stream` entry tells a library
on another stream to synchronise with yours. The interface has no type for `bfloat16`, so
such a tensor must go through DLPack.

A `GpuTensor` is not an array. To copy it to the host, use
[`copy_to_host`](#other-operations).

## A kernel on a raw pointer

A library that wants a bare address needs only the pointer and the stream handle. This
example uses them twice. First it launches a CuPy `RawKernel` that takes a
`const unsigned char*`. Then it calls the CUDA driver directly through `ctypes`.

```python
--8<-- "snippets/dlpack_rawkernel.py"
```

```text
driver call returned 0 | kernel counted 148195 | host copy counts 148195
```

Both the launch and the copy are queued on the export stream. They run after Forebay has
written the batch and before the buffer goes back.

A driver call needs a current CUDA context. CuPy has made the device's primary context
current in this thread. Forebay, torch and CuPy all use that one.

The example ends by waiting with `forebay._forebay.cuda_synchronize(device)`. It waits for
all work on the device, on every stream of the primary context, and releases the GIL while
it does. It is there for programs without an array library. For one stream,
`stream.synchronize()` is enough.

## Use two streams { #letting-go-release-ordering }

When you let go, the buffer returns to the pool after the work queued so far on the
**export stream**. Work on another stream does not count. Neither does work you queue on
the export stream *after* letting go.

If you use a second stream, make the export stream wait for it before the block ends.

```python
--8<-- "snippets/dlpack_release.py"
```

```text
two streams: sum 32967846
right after release the stale pointer still reads batch 0: True
after a few more batches it reads something else: the buffer was reused
```

The second half shows what goes wrong if you keep a pointer after `release()`. The address
still looks valid and reads the right data for a while. Then the pool reuses the buffer,
and the same address silently shows another batch.

`view.ptr` raises a `RuntimeError` after a release, but nothing can guard an address that
you have copied. The same is true of DLPack. An array made with `from_dlpack` owns the
buffer until you drop it, and dropping it is the release.

## Reinterpret or copy to the host { #other-operations }

**`reinterpret(dtype, shape)`** returns the same bytes as another dtype and shape. The
tensor must be contiguous and the number of bytes must match. It consumes the tensor and
returns a new one. If it raises `ValueError`, you can still use the original.

**`copy_to_host(buf)`** copies the tensor into a writable, C-contiguous buffer of exactly
`nbytes` bytes, such as a NumPy array. It consumes the tensor. It waits for the data,
queues the copy on the tensor's own stream (never the default one) and returns when the
copy is done. The GIL is released meanwhile. A strided tensor is copied as it is laid out
in memory. `to_numpy()` does this for every array of a batch.

```python
--8<-- "snippets/dlpack_host.py"
```

```text
ValueError: reinterpret: [7] float32 is 28 bytes, the tensor holds 196608
GpuTensor(int32 [16, 3072] on cuda:0) 196608
copied 196608 bytes; first row of pixels: [188 190 190 190 212 203]
RuntimeError: tensor already exported
```

## Common mistakes { #pitfalls }

- **Passing stream `0`.** CuPy's `Stream.null.ptr` and torch's
  `default_stream().cuda_stream` are `0`, and `export` rejects it. Pass `1` for the
  *legacy* default stream or `2` for the per-thread one. The legacy stream synchronises
  with other blocking streams, but not with streams created as non-blocking. A stream of
  your own is better.
- **Using the memory on a second stream** without making the export stream wait for it, as
  [above](#letting-go-release-ordering).
- **Passing `stream=None` or `-1` to `__dlpack__`.** Nothing waits on the way in or out,
  and the buffer may be overwritten as soon as the capsule is dropped. Do this only for a
  library that synchronises with the CPU.
- **Keeping a pointer after `release()`.** This is a use after free, even though it does
  not fail at once.
- **Holding views across steps.** The pool runs out of buffers.
- **Looking for an error at the launch.** An error in your kernel appears at the next
  synchronisation. When you debug, call `cuda_synchronize` or `stream.synchronize()`.
- **Launching on the wrong device.** `t.device` is the ordinal of the tensor's device.
  Make it current in your thread first, for example with `cp.cuda.Device(t.device).use()`.
- **Using a tensor twice.** A consumed tensor cannot be consumed again. If you drop a
  tensor or capsule without using it, the buffer returns to the pool.
- **Calling `cuda_synchronize` for a device that does not exist.** It raises
  `RuntimeError` (`invalid device ordinal`).

See also [`GpuTensor`][forebay._forebay.GpuTensor] in the reference. For kernels that
Forebay launches for you, see [Custom kernels and .map](kernels.md).
