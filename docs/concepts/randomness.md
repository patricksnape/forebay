# Randomness

In the [pipeline example](model.md#load-the-images), the first image at step
1000 came from row 42. You can ask for that batch twice and get the same random
crop. Yet when the same image appears in another epoch, you usually want a
different crop. How can both be true?

## The draw key

Forebay gives each occurrence of an image a number called a *draw key*.
You can find these numbers in `batch["draw"]`, an array of 64-bit integers
with one entry per sample. By default, the key depends on the seed and the
sample’s position in the plan.

Think of a crop and a flip as separate questions about the same image.
Each operation has its own identifier, so it can draw its random numbers
independently. `forebay.random.uniform(draw, op, k)` returns draw `k` for
operation `op`. The result depends only on those arguments. It doesn’t matter
which thread handles the image or how far ahead the loader reads.

### Which uses look the same

Suppose you give a rare image a higher [sampling weight](sampling.md) so the
model sees it twice in one epoch. The `draws` argument of `Plan` determines
whether those two uses share a key.

| `draws` | Second use in this epoch | First use in the next epoch |
|---|---|---|
| `forebay.Draws.PER_USE` (default) | New key | New key |
| `forebay.Draws.PER_EPOCH` | Same key | New key |
| `forebay.Draws.PER_ROW` | Same key | Same key |

Use `PER_EPOCH` to show the same crop each time you repeat an image within
an epoch. Use `PER_ROW` to keep one crop per image throughout training.
The same rule applies to video clip starts, which can help Forebay
[reuse decoded clips](reuse.md#decoded-pools-one-decode-several-uses).

A shared key reproduces the random parameters for one sample. Mixup, CutMix
and Mosaic also depend on the other samples in the batch. Changing which
samples share a GPU can change those results.

### Independent draws within a sample

The images of one sample share its key, so a photo and its mask get the same crop. When you want several
different crops of one photo, give each [`forebay.Image`][forebay.Image] a `random_group`. Forebay
combines the label with the sample's key, and every built-in transform of that image draws from the result.
[Several crops of one image](../guides/images.md#several-crops-of-one-image) has an example.
`batch["draw"]` stays the key of the sample.

## Your own random draws

To reproduce a custom transform, create a [`Random`][forebay.random.Random]
object from `batch["draw"]` inside your `.map` function. Here `jitter` draws
one scale factor for each vector. The example checks that both a second run
and a call to `item_at` reproduce the result.

```python
--8<-- "snippets/randomness_map.py"
```

```text
the same draws on a second run: True
item_at draws the same: True
```

`Random` provides `uniform`, `normal`, `integers`, `choice` and `permutation`.
Each call advances that object’s counter. Create a new object for each batch
or sample and make the calls in the same order to repeat the draws.

A global generator such as `numpy.random` can carry state across batches.
If you jump straight to step 1000, the generator hasn’t made the draws from
steps 0 to 999. Its next value can differ from the one you got in training.
A random torchvision transform applied to a whole batch can also give every
image the same parameters.

For [`forebay.Python`][forebay.Python], use `sample["draw"]`. In a
[Triton kernel](../guides/kernels.md), use `forebay.kernel.DRAWS` and
`forebay.kernels.rand.uniform(draw, op, k)`. The latter gives the same values
as `forebay.random.uniform`. Choose operation IDs from 256 to 65,535 for
custom draws. Built-in stages use lower IDs and `Random` uses higher ones.

## Other libraries

If a library accepts a generator or seed, derive it from the sample’s key.
For functions that use global generators, wrap the call in
[`r.seeded()`][forebay.random.Random.seeded]. This example does both.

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

Some objects, such as Albumentations’ `Compose`, keep their own generators.
Reseed them for each sample. With [`forebay.Python(worker_init=...)`][forebay.Python],
each worker thread can create its own object and pass it to `fn`.

`seeded()` saves the global generators for Python, NumPy and PyTorch, seeds
them from the sample key and restores them on exit. This includes PyTorch’s
CUDA generators once CUDA is initialised. The block uses a process-wide lock,
so only one Forebay worker can run a seeded block at a time. Passing a
generator directly avoids this lock.

Forebay’s own draws are reproducible across machines. Other libraries may
produce different results across versions or between CPU and GPU kernels.

## Compared with a torch DataLoader

When a transform uses a worker's random generator, changing the number of workers can change the
augmentation for a given sample. A torch dataset can instead derive its draws from a sample key.
The [worker comparison](../performance/pytorch.md#do-the-batches-depend-on-the-worker-count)
tests both strategies. Forebay's built-in stages use draw keys by default. In custom stages, use
the supplied key to reproduce draws when you change the thread count or resume training.
