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
s1, s2 = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)

# 1. Two streams. The buffer is released after the work queued on the export
# stream, so that stream must wait for the other one before the block ends.
for step, batch in pipe.steps():
    with batch["image"].export(s1.ptr) as v:
        # s2 starts after the batch is ready (s1 waited for it)
        s2.wait_event(s1.record())
        with s2:
            total = cp.asarray(v).sum(dtype=cp.int64)
        s1.wait_event(s2.record())  # s1, the export stream, waits for s2's work
    print("two streams: sum", int(total))
    break

# 2. After release the memory holds another batch. A raw pointer outlives the
# view, nothing more.
saved = None
for step, batch in pipe.steps():
    if step == 0:
        with batch["image"].export(s1.ptr) as v:
            ptr, nbytes = v.ptr, v.nbytes
            with s1:
                first = cp.asarray(v).copy()
        s1.synchronize()
        stale = cp.ndarray(
            (nbytes,),
            cp.uint8,
            cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(ptr, nbytes, None), 0),
        )
        print(
            "right after release the stale pointer still reads batch 0:",
            bool((stale == first.reshape(-1)).all()),
        )
    else:
        cp.cuda.Device().synchronize()
        if not bool((stale == first.reshape(-1)).all()):
            print(
                "after a few more batches it reads something else: the buffer was reused"
            )
            break
    del batch
