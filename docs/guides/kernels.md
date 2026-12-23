# Custom kernels and .map

The stock stages cover what the zoo's loaders need: decode, [augmentation](augment.md), Mixup, Mosaic,
heatmaps and text. For anything else, there are three ways to add your own work. From cheapest to most
flexible:

| | what you write | runs | per-batch Python |
|---|---|---|---|
| [`Pipeline.kernel`][forebay.Pipeline.kernel] | a Triton function and a declaration of its arguments | launched from Rust on the batch's columns, GIL released | none in the engine, else one call per batch |
| [`Pipeline.map`][forebay.Pipeline.map] | `fn(batch) -> batch` | your Python on the consumer's thread, GPU work queued on a side stream | one call per batch |
| [`forebay.Python`][forebay.Python] | `fn(sample) -> sample` | your Python in a thread pool, on Forebay's plan and IO | one call per sample |

## A first kernel, end to end

A kernel stage has two parts: a `@triton.jit` function, and a [`forebay.Kernel`][forebay.kernel.Kernel]
declaration that binds each of the function's parameters by name. This kernel scales every image by a
random gain per sample. The gain is drawn from the sample's draw key, which holds the plan seed and the sample's use, so it is
deterministic like the built-in ops:

```python
--8<-- "snippets/kernels_first.py"
```

```text
['bright', 'crop', 'draw', 'epoch', 'failures', 'flip', 'image', 'position', 'row']
torch.float32 (8, 3, 64, 64) from torch.uint8
gain [0.605, 1.469, 1.308, 0.907]
matches the keyed draw: True
```

`batch["bright"]` is the new column, and the input column is untouched. Forebay compiled the function for
this GPU once with Triton and cached it on disk, under `~/.cache/forebay/kernels` by default. It registered
the cubin with its Rust launcher. For each batch, it imports the `image` column, allocates `bright` on the
executor's stream, evaluates the grid and the numbers from the batch's shapes, and launches the kernel.
In a pipeline whose sources are images and tensors of a fixed shape, the kernels that directly follow `.transform`,
`.mosaic`, `.heatmaps` or `.mixup` run on the engine's own thread, and nothing in that per-batch path calls Python.
In the other pipelines, after a `.map`, and for a kernel that reads metadata such as `row` or a list column without
`pad=`, Python makes one call per batch to launch them. On this machine, the whole snippet takes 2.4 s with an empty
kernel cache and 2.0 s with a warm one.

Two practical points:

- Triton needs the `@triton.jit` function to be defined in a Python file. A function that is `exec`ed or
  typed into a bare REPL does not work.
- Forebay's draws are exposed to your kernel. `uniform(draw, op, k)` is the generator that every
  built-in op uses, keyed by the sample's draw key (`batch["draw"]`: the plan seed and the sample's use folded into
  one 64-bit key; with `Plan(draws=)`, the key of its row), and [`forebay.random.uniform(draw_keys, op, k)`][forebay.random.uniform]
  reproduces the draw in NumPy, as the last line above shows. The built-in ops use op ids below 256, so use ids from 256 up for your own.

## The declaration

The declaration is [`forebay.Kernel`][forebay.kernel.Kernel]`(fn, args, grid, constexprs=None, num_warps=4)`.
Its `args` hold one binding, by name, for each parameter of `fn` that is not a `constexpr`. A missing or
unknown name raises `ValueError`.

| binding | the parameter gets |
|---|---|
| [`forebay.In("col")`][forebay.kernel.In] | a pointer to a batch column, or to an earlier kernel's output; with `dtype=`, the dtype is checked per batch |
| [`forebay.Out("col", dtype, shape)`][forebay.kernel.Out] | a pointer to a new column that Forebay allocates; `zero=True` zeroes it, and `keep=False` makes it scratch that is not delivered |
| an `int` or a `forebay.kernel` expression | an `int32` (`forebay.kernel.i64(...)` gives an `int64`) |
| a `float` | a `float32` |
| a NumPy array | a pointer to a constant table, uploaded once |
| `forebay.kernel.SEED` | the plan seed (`int64`) |
| `forebay.kernel.DRAWS` | a pointer to the samples' draw keys (`int64`, one per sample), which already hold the plan seed: what built-in ops draw their random parameters from |

Shapes, numbers and the grid are **expressions over the inputs' shapes**, evaluated in Rust for each
batch. The building blocks are [`dim`][forebay.kernel.dim]`("image", 0)`,
[`numel`][forebay.kernel.numel], [`samples`][forebay.kernel.samples] (the batch's sample count),
[`cdiv`][forebay.kernel.cdiv], [`minimum`][forebay.kernel.minimum] and
[`maximum`][forebay.kernel.maximum], and the operators `+ - * //`. An output's shape may splice in an
input's dims ([`like`][forebay.kernel.like], [`dims`][forebay.kernel.dims]), and its dtype may follow an
input's ([`dtype_like`][forebay.kernel.dtype_like]). The grid is one to three of these expressions.
Anything that needs real per-batch Python logic belongs in a `.map`, not a kernel.

The kernel is compiled **per input dtype**, and the column's dtype picks the variant. The same declaration
therefore serves `uint8` and `float32` images, and each variant is compiled on first use.

## Several kernels, scratch columns, testing

Kernels in one stage run in order. A kernel can read an earlier kernel's output by naming that
`forebay.Out` column in a `forebay.In`. Outputs declared with `keep=False` are scratch and are not delivered. This example
mean-centres each image: a reduction kernel writes the per-sample mean to a scratch column, and a second
kernel subtracts it.

```python
--8<-- "snippets/kernels_chain.py"
```

```text
torch : Tensor (8, 3, 64, 64) means are zero: True | scratch kept: False
dlpack: GpuTensor(float32 [8, 3, 64, 64] on cuda:0)
        True
K.run : ['centred'] True
```

The stage works under every output. `to_torch` hands out tensors, and `to_dlpack` hands out
[`GpuTensor`][forebay._forebay.GpuTensor]s ([Raw pointers and streams](dlpack.md)). A stage's shapes and
numbers read only its inputs, so one stage output cannot size another.

[`forebay.kernel.run`][forebay.kernel.run] runs the same declarations on arrays outside a pipeline, which is
how to unit-test a kernel. `samples()` counts the draw keys, so give `run` the `draws` argument when a
kernel uses `samples()`.

For clusters without a compiler, `forebay.kernels.bundle` builds a kernel directory offline, and
`forebay.kernels.cache(dir, compile=False)` makes Forebay load kernels only from it. A missing kernel then
raises [`forebay.errors.KernelNotCached`][forebay.errors.KernelNotCached]. With fallback turned off, Forebay also
refuses the wheel's embedded PTX for the built-in kernels. The [kernel reference](../reference/kernels.md) has every expression and option.

## `.map`: your function on the batch

`pipe.map(fn)` calls `fn(batch) -> batch` for every batch, after the sources and the stages before it.
Several `.map`s compose in order. `batch` is a dict of the output library's arrays: torch tensors under
`to_torch`, and [`GpuTensor`][forebay._forebay.GpuTensor]s or NumPy arrays under `to_dlpack` or
`to_numpy`.

```python
--8<-- "snippets/kernels_map.py"
```

```text
.map   : (8,) cuda:0 float
.python: {'img': ((8, 32, 32, 3), 'torch.uint8', 'cuda'), 'gain': ((8,), 'torch.float64', 'cuda')}
```

With torch outputs, overlap is on by default. The `.map`s of batch k+1 are launched on a **side CUDA
stream** before batch k is handed out, so their GPU work runs next to your training step. Your stream waits
for that work before the batch is yours, the inputs are kept alive until then, and `state_dict()` still
resumes exactly.

For this to work, `fn` must only queue GPU work. A `.item()`, a `.cpu()` or any other host sync stalls the
thread that launches it. Give such a function `overlap=False`, and it then runs inline on the current
stream. The setting applies to the pipeline's map stages as a whole, including `.transform` and `.kernel`.
Outputs without CUDA streams, `to_dlpack` and `to_numpy`, run their map stages inline.

A `.map` costs one Python call per batch on the consumer's thread, between the sources' batches. Its host
time for draws, launches and uploads adds to every step, even when the GPU is idle. For that reason,
[`pipe.explain()`][forebay.Pipeline.explain] reports each stage's host time per batch and flags map stages
that take a large share of the loop's wait.

Python stages hold the GIL, so a helper thread does not help them. A stage that does GIL-free work, such
as a `forebay.Text` source with `forebay.text.Tokenizer`, is prefetched on helper threads by default. In practice, batch-level
torch code is fine in a `.map`, but per-sample Python loops are not; use a `forebay.Python` source or a kernel for those.

## `forebay.Python`: your function on each sample

`forebay.Pipeline(plan, forebay.Python(fn, columns=[...]))` is a source, not a stage. Forebay plans every step,
with the shuffle, filters, weights, rules, window plans, ranks, resume and `plan.view` all applying. It reads each planned row's columns ahead with its
own ranged and coalesced IO, and calls `fn(sample)` on a pool of threads.

`sample` is a dict that holds:

- the `row`, `position`, `epoch` and `copy`;
- a `draw`, the use's draw key (the `batch["draw"]` that a built-in source gives the same use), which is the same for any
  thread count, rank layout or resume. Draw from it with `forebay.random.uniform(draw, op, k)` and
  `forebay.random.normal(draw, op, k)`;
- the blob columns, as zero-copy read-only views (call `bytes(x)` to keep one);
- the attributes requested with a `forebay.Fields(...)` source beside it;
- `read(rows, columns)`, for reading extra rows such as mosaic partners, pairs or negatives.

The results are collated in plan order, and you can supply a custom collate function (`collate=`). `device=`
moves the batch to the device. Without it, the batch **stays on the host**, even after
`.to_torch("cuda:0")`.

Use `forebay.Python` for what no built-in source reads: a format Forebay does not decode, or a library that wants bytes, such
as OpenCV, a tokenizer or `pydicom`. Libraries that release the GIL, such as OpenCV, PIL decoding, NumPy and
torchvision io, scale with the thread count. Pure-Python work does not, and `pipe.explain()` says so when
the function's threads are saturated. `on_error=forebay.OnError.REPLACE` swaps a failing sample for another
sample of its batch, and counts it in `batch["failures"]`. The slot's `row` and `position` are then those of the
sample it holds, so a logged prediction leads back to the bytes the model saw. A partial epoch's last batch holds
only its real samples, and `to_torch(max_failures=)` counts failures, whatever structure the function and its
collate return.

## Which to use

| you want to | use |
|---|---|
| apply a per-pixel or per-element op to a batch column, deterministic per sample, with no Python per batch | `.kernel` |
| combine the stock ops differently | [`.transform`](augment.md) (it is already fused) |
| run torch code on the batch: a loss-side transform, bookkeeping, attaching annotations by row | `.map` (GPU work only) |
| run a transform that needs host data or host syncs | `.map(overlap=False)` |
| decode a format Forebay has no source for, or call a CPU library on bytes | `forebay.Python` |

The built-in heatmap stage is declared as a `forebay.Kernel` and prebuilt into the wheel. A kernel of yours
therefore stands on the same footing as a stock op: the same launcher, the same keyed randomness, and no
Python per batch.

The costs to keep in mind are these. A kernel is compiled once per input dtype, on the first batch, and
cached on disk. A `.map` costs a Python call per batch on the training loop's thread. A `forebay.Python` source costs
a Python call per sample on its threads, and holds the GIL unless the library inside releases it.
