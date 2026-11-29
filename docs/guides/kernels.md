# Custom kernels and .map

The stock stages (decode, [augmentation](augment.md), Mixup, Mosaic, heatmaps, text) cover what the
zoo's loaders need. For the rest there are three ways to add your own work, from cheapest to most
flexible:

| | what you write | runs | per-batch Python |
|---|---|---|---|
| [`Pipeline.kernel`][forebay.Pipeline.kernel] | a Triton function and a declaration of its arguments | launched from Rust on the batch's columns, GIL released | none |
| [`Pipeline.map`][forebay.Pipeline.map] | `fn(batch) -> batch` | your Python on the consumer's thread, GPU work queued on a side stream | one call per batch |
| [`Pipeline.python`][forebay.Pipeline.python] | `fn(sample) -> sample` | your Python in a thread pool, on forebay's plan and IO | one call per sample |

## A first kernel, end to end

A kernel stage has two parts: a `@triton.jit` function, and a [`forebay.Kernel`][forebay.kernel.Kernel]
declaration that binds each of the function's parameters by name. This one scales every image by a
random gain per sample, drawn so that it is deterministic like the built-in ops (the plan seed and the
sample's stream position):

```python
--8<-- "snippets/kernels_first.py"
```

```text
['bright', 'crop', 'epoch', 'failures', 'flip', 'image', 'label', 'position', 'row', 'skipped']
torch.float32 (8, 3, 64, 64) from torch.uint8
gain [1.128, 0.586, 1.005, 0.84]
matches the keyed draw: True
```

`batch["bright"]` is the new column; the input column is untouched. What happened: forebay compiled the
function for this GPU once (Triton, cached on disk, under `~/.cache/forebay/kernels` by default),
registered the cubin with its Rust launcher, and per batch it imports the `image` column, allocates
`bright` on the executor's stream, evaluates the grid and the numbers from the batch's shapes, and
launches. Nothing in that per-batch path calls Python. (On this machine the whole snippet takes 2.4 s
with an empty kernel cache and 2.0 s with a warm one.)

Two practical points: Triton needs the `@triton.jit` function to be defined in a Python file (not
`exec`ed or typed into a bare REPL); and forebay's draws are exposed to your kernel: `uniform(seed,
position, op, k)` is the generator every built-in op uses, so `forebay.geometric.uniform(seed, positions,
op, k)` reproduces the draw in NumPy (the last line above). Use op ids from 256 up for your own (the
built-ins use the ones below 256).

## The declaration

[`forebay.Kernel`][forebay.kernel.Kernel]`(fn, args, grid, constexprs=None, num_warps=4)`. `args` has one binding per
non-`constexpr` parameter of `fn`, by name (a missing or unknown name raises `ValueError`):

| binding | the parameter gets |
|---|---|
| [`forebay.In("col")`][forebay.kernel.In] | a pointer to a batch column (or to an earlier kernel's output); `dtype=` checks it per batch |
| [`forebay.Out("col", dtype, shape)`][forebay.kernel.Out] | a pointer to a new column forebay allocates; `zero=True` zeroes it, `keep=False` makes it scratch (not delivered) |
| an `int` or an `forebay.kernel` expression | `int32` (`forebay.kernel.i64(...)` for `int64`) |
| a `float` | `float32` |
| a NumPy array | a pointer to a constant table, uploaded once |
| `forebay.kernel.SEED` | the plan seed (`int64`) |
| `forebay.kernel.POSITIONS` | a pointer to the samples' stream positions (`int64`, one per sample) |

Shapes, numbers and the grid are **expressions over the inputs' shapes**, evaluated in Rust per batch:
[`dim`][forebay.kernel.dim]`("image", 0)`, [`numel`][forebay.kernel.numel],
[`samples`][forebay.kernel.samples] (the batch's sample count), [`cdiv`][forebay.kernel.cdiv],
[`minimum`][forebay.kernel.minimum] / [`maximum`][forebay.kernel.maximum] and `+ - * //`. Output shapes
may splice an input's dims ([`like`][forebay.kernel.like], [`dims`][forebay.kernel.dims]) and its dtype
may follow an input's ([`dtype_like`][forebay.kernel.dtype_like]). `grid` is one to three of them.
Anything that needs real per-batch Python logic is a `.map`, not a kernel.

The kernel is compiled **per input dtype** (the column's dtype picks the variant): the same declaration
serves `uint8` and `float32` images, each compiled on first use.

## Several kernels, scratch columns, testing

Kernels in one stage run in order and may read earlier outputs with `forebay.In` of an `forebay.Out` column;
`keep=False` outputs are scratch and are not delivered. This one mean-centres each image: a reduction
kernel writes the per-sample mean to scratch, the second kernel subtracts it.

```python
--8<-- "snippets/kernels_chain.py"
```

```text
torch : Tensor (8, 3, 64, 64) means are zero: True | scratch kept: False
dlpack: GpuTensor(float32 [8, 3, 64, 64] on cuda:0)
        True
K.run : ['centred'] True
```

The stage works under every output: `to_torch` hands tensors, `to_dlpack` hands
[`GpuTensor`][forebay._forebay.GpuTensor]s (see [Raw pointers and streams](dlpack.md)). A stage's shapes
and numbers read inputs only: a stage output cannot size another output. [`forebay.kernel.run`][forebay.kernel.run]
runs the same declarations on arrays outside a pipeline, which is the way to unit-test a kernel; note
that `samples()` counts the `positions`, so pass `positions=` to `run` when a kernel uses it.

For clusters without a compiler, `forebay.kernels.bundle` builds a kernel directory offline and
`forebay.kernels.cache(dir, compile=False)` makes forebay load only from it (a missing kernel raises
`KernelNotCached`; `fallback=False` also refuses the wheel's embedded PTX for the built-ins). The
[kernel reference](../reference/kernels.md) has every expression and option.

## `.map`: your function on the batch

`pipe.map(fn)` calls `fn(batch) -> batch` for every batch, after the lanes and the stages before it
(several `.map`s compose in order). `batch` is a dict of the output library's arrays: torch tensors under
`to_torch`, [`GpuTensor`][forebay._forebay.GpuTensor]s or NumPy arrays under `to_dlpack` / `to_numpy`.

```python
--8<-- "snippets/kernels_map.py"
```

```text
.map   : (8,) cuda:0 float
.python: {'img': ((8, 32, 32, 3), 'torch.uint8', 'cuda'), 'gain': ((8,), 'torch.float64', 'cuda')}
```

With `overlap=True` (the default, torch outputs), batch k+1's `.map`s are launched on a **side CUDA
stream** before batch k is handed out, so their GPU work runs next to your training step; your stream
waits for it before the batch is yours, the inputs are kept alive until then, and `state_dict()` still
resumes exactly. For that `fn` must only queue GPU work: a `.item()`, `.cpu()` or any host sync stalls
the thread that launches it. Such a function takes `overlap=False`, and then runs inline on the current
stream. The flag applies to the pipeline's map stages as a whole (`.augment`, `.kernel`, ... included). Outputs without CUDA streams (`to_dlpack`,
`to_numpy`) run inline.

What a `.map` costs: one Python call per batch on the consumer's thread, between the lanes' batches. Its
host time (draws, launches, uploads) adds to every step even when the GPU is idle, which is why
[`pipe.explain()`][forebay.Pipeline.explain] reports each stage's host time per batch and flags map
stages that take a large share of the loop's wait. Python stages hold the GIL, so a helper thread does not
help them; a stage that does GIL-free work (`.text` with
`forebay.Tokenizer`) is prefetched on helper threads by default. In practice: batch-level torch is
fine, per-sample Python loops inside a `.map` are not (use `.python` or a kernel).

## `.python`: your function on each sample

`.python(fn)` is a lane, not a stage: forebay plans every step (shuffle, `where` / weights / rules, window
plans, ranks, resume, `plan_view`), reads each planned row's `columns` ahead with its own ranged and
coalesced IO, and calls `fn(sample)` in `threads` threads. `sample` is a dict: `row`, `position`, `epoch`,
`copy`, a `seed` and a NumPy `rng` seeded from it (deterministic per use: the same for any thread count,
rank layout or resume), the blob columns as zero-copy read-only views (`bytes(x)` to keep one), the
`.fields(...)` attributes, and `read(rows, columns)` for extra rows (mosaics, pairs, negatives). Results
are collated in plan order (`collate=` for a custom one); `device=` moves the batch (as above, without it
the batch **stays on the host** even after `.to_torch("cuda:0")`).

Use it for what has no lane: a format forebay does not decode, a library that wants bytes (OpenCV,
a tokenizer, `pydicom`). Libraries that release the GIL (OpenCV, PIL decoding, NumPy, torchvision
io) scale with `threads`; pure-Python work does not, and `pipe.explain()` says so when `fn`'s threads
are saturated. `on_error=forebay.OnError.REPLACE` swaps a failing sample for another of its batch (counted in
`batch["failures"]`).

## Which to use

| you want to | use |
|---|---|
| a per-pixel or per-element op on a batch column, deterministic per sample, no Python per batch | `.kernel` |
| the stock ops in a different combination | [`.augment`](augment.md) (it is already fused) |
| torch code on the batch: a loss-side transform, bookkeeping, attaching annotations by row | `.map` (GPU work only) |
| a transform that needs host data or host syncs | `.map(overlap=False)` |
| to decode a format forebay has no lane for, or to call a CPU library on bytes | `.python` |

The built-in heatmap stage is declared as a `forebay.Kernel` and prebuilt into the wheel, so a kernel of yours
has the same footing as a stock op: the same launcher, the same keyed randomness, no Python per batch.
The costs to keep in mind: a kernel is compiled once per input dtype (the first batch; cached on disk),
`.map` costs a Python call per batch on the training loop's thread, and `.python` costs a Python call
per sample on `threads` threads, holding the GIL unless the library inside releases it.
