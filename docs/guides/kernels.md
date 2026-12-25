# Custom kernels and .map

Forebay comes with decoding, [augmentation](augment.md), Mixup, Mosaic, heatmaps and text.
When you need something else, you can add your own work in one of three places.

| | What you write | Where it runs | Python cost |
|---|---|---|---|
| [`Pipeline.map`][forebay.Pipeline.map] | `fn(batch) -> batch` | In Python, on the thread that asks for batches. With torch, its GPU work goes to a side stream. | One call per batch |
| [`Pipeline.kernel`][forebay.Pipeline.kernel] | A GPU function in Triton, and a declaration of its arguments | Launched from Rust on the batch, without the GIL | None in the engine, otherwise one call per batch |
| [`forebay.Python`][forebay.Python] | `fn(sample) -> sample` | In Python, on a pool of threads, with Forebay's plan and reads | One call per sample |

If you are not sure, start with `.map`. It is ordinary torch code. Move to a kernel when
you want no Python in the loop, and to `forebay.Python` when you have to work on one
sample at a time. [Which to use](#which-to-use) lists common cases.

## A first kernel, end to end

Suppose you want to brighten or darken each image by a random amount. A kernel stage for
this has two parts:

- a function marked `@triton.jit`, which runs on the GPU;
- a [`forebay.kernel.Kernel`][forebay.kernel.Kernel] declaration, which says what to pass for
  each parameter of the function.

```python
--8<-- "snippets/kernels_first.py"
```

```text
['bright', 'crop', 'draw', 'epoch', 'failures', 'flip', 'image', 'position', 'row']
torch.float32 (8, 3, 64, 64) from torch.uint8
gain [0.605, 1.469, 1.308, 0.907]
matches the keyed draw: True
```

`batch["bright"]` is the new column. The input column, `batch["image"]`, is unchanged.

### What happens when it runs

Triton compiles the function for your GPU the first time. Forebay stores the result on
disk, under `~/.cache/forebay/kernels` by default, and registers it with its launcher in
Rust. In one run, the whole snippet took 2.4 s with an empty cache and 2.0 s with a full
one.

For each batch, Forebay then imports the `image` column, allocates `bright` on the
executor's stream, works out the grid and the numbers from the shapes in the batch, and
launches the kernel.

Triton needs the source file of the function. Define it in a Python file. A function made
with `exec` or typed into a bare REPL does not work.

### Draw random numbers in a kernel

`uniform(draw, op, k)` is the generator that Forebay's own operations use. Its first
argument is the sample's *draw key*, a 64-bit number that combines the plan's seed with
this use of the sample. (With `Plan(draws=)`, it is the key of the row.) The same key
always gives the same gain.

`batch["draw"]` holds the keys.
[`forebay.random.uniform(draw_keys, op, k)`][forebay.random.uniform] repeats the draw in
NumPy, which is how the last line of the example checks the result.

`op` is a number that keeps the draws of different operations apart. Forebay's own use the
numbers below 256. Use 256 to 65,535 for yours.

### When Python launches the kernel

The engine can launch your kernel from its own thread, with no Python per batch, if both
of these hold:

- the sources are images and tensors of a fixed shape;
- the kernel directly follows `.transform`, `.mosaic`, `.heatmaps` or `.mixup`.

Otherwise Python makes one call per batch to launch it. That is also the case after a
`.map`, and for a kernel that reads metadata such as `row`, or a list column without
`pad=`.

## The declaration

A declaration is
[`forebay.kernel.Kernel`][forebay.kernel.Kernel]`(fn, args, grid, constexprs=None, num_warps=4)`.
In `args`, give one binding for each parameter of `fn` that is not a `constexpr`, by name.
A missing or unknown name raises `ValueError`.

| Binding | What the parameter gets |
|---|---|
| [`forebay.kernel.In("col")`][forebay.kernel.In] | A pointer to a column of the batch, or to the output of an earlier kernel. With `dtype=`, Forebay checks the dtype of every batch. |
| [`forebay.kernel.Out("col", dtype, shape)`][forebay.kernel.Out] | A pointer to a new column that Forebay allocates. `zero=True` fills it with zeros. `keep=False` makes it scratch memory, which is not delivered. |
| An `int` or a `forebay.kernel` expression | An `int32`. `forebay.kernel.i64(...)` gives an `int64`. |
| A `float` | A `float32` |
| A NumPy array | A pointer to a constant table, uploaded once |
| `forebay.kernel.SEED` | The plan's seed, as `int64` |
| `forebay.kernel.DRAWS` | A pointer to the draw keys, one `int64` per sample. They already include the plan's seed. The built-in operations draw from them. |

### Sizes that depend on the batch

Shapes, numbers and the grid can be *expressions* over the shapes of the inputs. Rust
evaluates them for each batch.

| Expression | Meaning |
|---|---|
| [`dim`][forebay.kernel.dim]`("image", 0)` | One dimension of an input |
| [`numel`][forebay.kernel.numel]`("image")` | The number of elements of an input |
| [`samples`][forebay.kernel.samples]`()` | The number of samples in the batch |
| [`cdiv`][forebay.kernel.cdiv], [`minimum`][forebay.kernel.minimum], [`maximum`][forebay.kernel.maximum] | Division rounded up, the smaller and the larger of two values |
| `+`, `-`, `*`, `//` | Arithmetic |
| [`like`][forebay.kernel.like], [`dims`][forebay.kernel.dims] | The dimensions of an input, for use in the shape of an output |
| [`dtype_like`][forebay.kernel.dtype_like] | The dtype of an input, for use as the dtype of an output |

The grid is one to three of these expressions. If you need real Python logic for each
batch, use a `.map` instead.

### One kernel, several dtypes

Forebay compiles a kernel for each input dtype it meets, on first use. The same
declaration therefore works for `uint8` and `float32` images.

## Several kernels, scratch columns, testing

What if one kernel needs the result of another? Pass both to `.kernel`. They run in order,
and the second can read an output of the first by naming it in a `forebay.kernel.In`.

This example makes the mean of each image zero. The first kernel writes the means to a
scratch column, and the second subtracts them.

```python
--8<-- "snippets/kernels_chain.py"
```

```text
torch : Tensor (8, 3, 64, 64) means are zero: True | scratch kept: False
dlpack: GpuTensor(float32 [8, 3, 64, 64] on cuda:0)
        True
K.run : ['centred'] True
```

The shapes and numbers of a stage come only from the inputs of the stage. One output
cannot set the size of another in the same stage.

The same pipeline works with every output. `to_torch` gives tensors, and `to_dlpack` gives
[`GpuTensor`][forebay._forebay.GpuTensor]s ([Raw pointers and streams](dlpack.md)).

### Test a kernel

[`forebay.kernel.run`][forebay.kernel.run] runs the same declarations on arrays of your
own, without a pipeline. The last line of the example uses it. `samples()` counts the draw
keys, so pass `draws` if a kernel uses `samples()`.

### Run without a compiler

Some clusters have no compiler. Build a directory of kernels in advance with
`forebay.kernels.bundle`, then call `forebay.kernels.cache(dir, compile=False)` to load
kernels only from there. A kernel that is missing raises
[`forebay.errors.KernelNotCached`][forebay.errors.KernelNotCached]. If you turn fallback
off, Forebay also refuses the compiled built-in kernels (PTX) that come in the wheel. The
[kernel reference](../reference/kernels.md) has every expression and option.

## `.map`: your function on the batch { #map-your-function-on-the-batch }

`pipe.map(fn)` calls `fn(batch)` for every batch, after the sources and the stages before
it, and passes on what it returns. If you add several, they run in order.

`batch` is a dict. Its arrays are torch tensors with `to_torch`,
[`GpuTensor`][forebay._forebay.GpuTensor]s with `to_dlpack` and NumPy arrays with
`to_numpy`.

```python
--8<-- "snippets/kernels_map.py"
```

```text
.map   : (8,) cuda:0 float
.python: {'img': ((8, 32, 32, 3), 'torch.uint8', 'cuda'), 'gain': ((8,), 'torch.float64', 'cuda')}
```

The second half of the example uses `forebay.Python`, described
[below](#forebaypython-your-function-on-each-sample).

### Overlap with the training step

With torch, Forebay runs your function for the next batch before it hands you the current
one. The GPU work goes to a *side stream*, so it runs next to your training step. Your own
stream waits for that work before you use the batch, and the inputs stay alive until then.
`state_dict()` still resumes exactly.

This works only if the function does nothing but queue GPU work. A `.item()`, a `.cpu()`
or anything else that waits for the GPU stalls the thread. Pass `overlap=False` for such a
function, as the example does for `batch_mean`. It then runs inline, on the current
stream.

The setting applies to all map stages of the pipeline, including `.transform` and
`.kernel`. `to_dlpack` and `to_numpy` have no CUDA streams of their own and always run map
stages inline.

### Keep it cheap

A `.map` runs once per batch on the thread that asks for batches. The time it takes on the
CPU, for draws, launches and uploads, adds to every step, even when the GPU is idle.
[`pipe.explain()`][forebay.Pipeline.explain] reports this time for each stage and flags
the ones that take a large share of the wait.

Torch code that works on the whole batch is usually fine. A Python loop over the samples
is not. Use a `forebay.Python` source or a kernel for that.

A helper thread would not help a Python stage, because it holds the GIL. Stages that work
without the GIL, such as a `forebay.Text` source with `forebay.text.Tokenizer`, are
prefetched on helper threads by default.

## `forebay.Python`: your function on each sample { #forebaypython-your-function-on-each-sample }

Use `forebay.Python` when no built-in source reads your data. The format may be one that
Forebay does not decode, or a library such as OpenCV, a tokenizer or `pydicom` may want
the bytes.

`forebay.Python(fn, columns=[...])` is a source, not a stage, so it goes in
`forebay.Pipeline(plan, ...)`. Forebay still plans every step, with the shuffle, filters,
weights, rules, window plans, ranks, resuming and `plan.view`. It reads the columns of
each planned row ahead of time, in ranges that it joins where it can, and calls
`fn(sample)` on a pool of threads.

### What the function receives

`sample` is a dict.

| Entry | What it holds |
|---|---|
| `row`, `position`, `epoch`, `copy` | Where the sample is in the dataset and the plan |
| `draw` | The draw key, the same as the `batch["draw"]` of a built-in source. It does not depend on the number of threads, the layout of ranks or a resume. Pass it to `forebay.random.uniform(draw, op, k)` or `forebay.random.normal(draw, op, k)`. |
| Each blob column | A read-only view of the bytes, without a copy. Call `bytes(x)` to keep them. |
| Each column of a `forebay.Fields(...)` source beside it | The value for this row |
| `read` | A function, `read(rows, columns)`, that reads other rows, for example the partners of a mosaic, pairs or negatives |

### What you get back

Forebay joins the results into a batch in the order of the plan. Pass `collate=` to do
this yourself.

The batch goes where `.to_torch(...)` sends it: `.to_torch("cuda:0")` moves it to that GPU. Pass
`device=` to send it somewhere else.

The last batch of a partial epoch holds only its real samples.

### When a sample fails

By default, an exception in the function stops the loop. With
`on_error=forebay.OnError.REPLACE`, Forebay puts another sample of the batch in its place
and counts it in `batch["failures"]`. The `row` and `position` of the slot are then those
of the sample it holds, so a logged prediction leads back to the bytes the model saw.

`to_torch(max_failures=)` counts these failures too, whatever structure your function and
`collate` return.

### Does it scale?

It depends on the GIL. OpenCV, PIL's decoders, NumPy and torchvision's io release it, and
get faster with more threads. Pure Python code does not. `pipe.explain()` tells you when
the threads of your function are saturated.

## Which to use

| You want to | Use |
|---|---|
| Change each pixel or element of a column, with random draws per sample and no Python per batch | `.kernel` |
| Combine Forebay's own operations differently | [`.transform`](augment.md), which already fuses them |
| Run torch code on the batch, such as part of the loss, bookkeeping or attaching annotations by row | `.map`, with GPU work only |
| Run a transform that needs data on the host, or waits for the GPU | `.map(overlap=False)` |
| Decode a format that Forebay has no source for, or call a CPU library on bytes | `forebay.Python` |

Each has a cost.

- **A kernel** is compiled on the first batch, once per input dtype, and stored on disk.
- **A `.map`** costs a Python call per batch on the thread of the training loop.
- **`forebay.Python`** costs a Python call per sample on its threads. It holds the GIL
  unless the library you call releases it.

Your kernels are not second-class. Forebay's own heatmap stage is a `forebay.kernel.Kernel`,
compiled in advance for the wheel. Yours use the same launcher and the same random draws.
