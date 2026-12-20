# Randomness

Every random choice forebay makes for a sample is a function of the plan's seed and of that sample. Nothing
depends on the run so far, the thread that did the work, or the number of GPUs. A sample is augmented the same
way after a resume, on another machine, under another rank layout, and when
[`item_at`][forebay.Pipeline.item_at] or [`batch_at`][forebay.Pipeline.batch_at] shows it in advance. This page
explains where the randomness comes from, and how to keep your own code, and other libraries, under the same rule.

## The draw key

Each sample carries a **draw key**, `batch["draw"]`: one 64-bit value (an int64 array, one per sample) that folds
the plan's seed together with the sample's use of its row. Every random draw a stage makes for the sample comes
from that key and nothing else, through a counter-based generator: the `k`-th draw of operation `op` is
`forebay.random.uniform(draw, op, k)`, a pure function with no state. Two plans with different seeds give
different keys; the same plan gives the same keys on any machine.

### Which uses look the same

A row can be used several times: weights above 1 repeat it within an epoch, and every epoch uses it again.
`Plan(draws=)` says which of those uses share a draw key, and so draw the same crop, flip and augmentation
parameters:

| `draws` | a row's repeats within an epoch | the same row in the next epoch |
|---|---|---|
| `forebay.Draws.PER_USE` (default) | augmented afresh | augmented afresh |
| `forebay.Draws.PER_EPOCH` | exact | augmented afresh |
| `forebay.Draws.PER_ROW` | exact | exact |

`PER_EPOCH` oversamples a rare class without adding augmentation noise to its repeats. `PER_ROW` gives each row
a fixed augmentation, as an augmented copy of the dataset made once would, without storing one. The rule covers
the sources' crops and flips, video clip starts and every built-in stage. Ops that combine samples, such as mixup,
CutMix and mosaic, pair each sample with others in its batch, so their outputs differ between repeats. Exact
repeats also let the video decoded pool keep the clips needed soonest
([Reuse](reuse.md#decoded-pools-one-decode-several-uses)).

## Your own random draws

[`forebay.random.Random`][forebay.random.Random] draws from a sample's key, or from a batch's keys with one row per
sample. In a `.map`:

```python
--8<-- "snippets/randomness_map.py"
```

```text
the same draws on a second run: True
item_at draws the same: True
```

`Random` has `uniform`, `normal`, `integers`, `choice` and `permutation`. Each call takes the next draws, so two
calls give different values, and the values depend only on the key and on the calls made before on the same
object. Use one `Random` per batch (or per sample) and make the same calls in the same order, and the draws repeat.

Do not draw from `torch.rand`, `numpy.random` or `random` in a `.map`: those generators carry state from batch to
batch, so a resume, a different thread or `item_at` draws something else. A torchvision random transform applied
to a whole batch has a second problem: it draws one set of parameters for every sample of the batch.

In a `forebay.Python` function, the sample's key is `sample["draw"]`. In a [Triton kernel](../guides/kernels.md), the
keys arrive through `forebay.kernel.DRAWS`, and `forebay.kernels.rand.uniform(draw, op, k)` gives the same values
as `forebay.random.uniform`. The built-in stages use op ids below 256 and `Random` uses ids from 65,536 up, so
ids 256 to 65,535 are free for draws of your own.

## Other libraries

A library that keeps its own generator takes a seed drawn from the key; code that draws from the process's global
generators runs inside [`Random.seeded`][forebay.random.Random.seeded]:

```python
--8<-- "snippets/randomness_libraries.py"
```

```text
the same draws on a second run: True
```

| The library draws from | Use | For example |
|---|---|---|
| its own seedable generator | `r.seed()` (`r.seed(bits=32)` where 32 bits are the limit) | Albumentations: `aug.set_random_seed(r.seed())`; OpenCV: `cv2.setRNGSeed(r.seed(bits=32))` |
| a NumPy `Generator` | `r.numpy()` | code that takes `rng=` |
| a `torch.Generator` | `r.torch(device)` | functions that take `generator=` |
| JAX keys | `r.jax()`: one key, or a key array for a batch | `jax.random.uniform(key)`, `jax.vmap` over a batch's keys |
| the global generators | `with r.seeded():` | torchvision's random transforms, `torch.rand`, `numpy.random`, `random` |

An object that keeps its own generator, such as an Albumentations `Compose`, is reseeded for every sample, so
threads must not share one: build one per worker thread with
[`forebay.Python(worker_init=)`][forebay.Python], and `fn` receives its thread's object.

`seeded()` seeds torch's generators (the CPU's, and every CUDA device's once CUDA is initialised), `numpy.random`'s
and `random`'s from the sample's key, and restores them when the block ends. The global generators are shared by
every thread, so the block holds a process-wide lock: on `forebay.Python`'s worker threads, seeded blocks run one at a
time while the rest of each sample's work runs in parallel. Code that keeps its own generator, or draws its
parameters from `Random` and calls deterministic functions, needs no lock.

forebay's own draws are the same bit for bit everywhere. A seeded library is reproducible on the same versions
and hardware: its results can change between library versions, or between its CPU and GPU kernels.

## Compared with a torch DataLoader

When a transform uses a worker's random generator, changing the number of workers can change the
augmentation for a given sample. A torch dataset can instead derive its draws from a sample key.
The [worker comparison](../guides/migrate-pytorch.md#do-the-batches-depend-on-the-worker-count)
tests both strategies. Forebay's built-in stages use draw keys by default. In custom stages, use
the supplied key to reproduce draws when you change the thread count or resume training.
