import cupy as cp

import forebay

plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"),
    global_batch_size=16,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.Resize(73), forebay.CenterCrop(64))
    .to_dlpack(0)
)
# any stream: one you create, torch's or a C library's
stream = cp.cuda.Stream(non_blocking=True)

it = iter(pipe)
_, batch = next(it)
t = batch["image"]
print(
    t,
    "| device",
    t.__dlpack_device__(),
    "| strides",
    t.strides,
    "| nbytes",
    t.nbytes,
)

# forebay accepts 1 for the legacy default stream, 2 for the per-thread default
# stream, or a CUstream. It does not accept 0.
print("CuPy's null stream is", cp.cuda.Stream.null.ptr, "- pass 1 for it:")
try:
    t.export(cp.cuda.Stream.null.ptr)
except ValueError as e:
    print("  ValueError:", e)

with t.export(stream.ptr) as view:  # `stream` waits for the batch to be ready
    ptr_is_int = isinstance(view.ptr, int)
    assert ptr_is_int
    our_stream = view.stream == stream.ptr
    assert our_stream
    print(
        "view:",
        view.dtype,
        view.shape,
        "strides",
        view.strides,
        "nbytes",
        view.nbytes,
        "device",
        view.device,
        "| ptr is an int:",
        ptr_is_int,
        "| export stream is ours:",
        our_stream,
    )
    cai = view.__cuda_array_interface__
    cai_ours = cai["stream"] == stream.ptr
    assert cai_ours
    print(
        "CAI:",
        {k: cai[k] for k in ("version", "typestr", "shape", "strides")},
        "| stream is ours:",
        cai_ours,
    )
    with stream:  # every use of the memory is queued on `stream`
        # CuPy reads __cuda_array_interface__ (strides in bytes)
        mean = cp.asarray(view).mean()
print("released:", view.released, "| mean:", round(float(mean), 2))
try:
    view.ptr
except RuntimeError as e:
    print("RuntimeError:", e)

# Exporting consumes the tensor.
try:
    t.nbytes
except RuntimeError as e:
    print("RuntimeError:", e)

# bfloat16 has no __cuda_array_interface__ typestr: take it through DLPack.
_, batch = next(
    iter(
        forebay.Pipeline(plan, forebay.Image())
        .transform(forebay.Resize(73), forebay.CenterCrop(64), dtype="bfloat16")
        .to_dlpack(0)
    )
)
with batch["image"].export(1) as view:
    try:
        view.__cuda_array_interface__
    except ValueError as e:
        print("ValueError:", e)
