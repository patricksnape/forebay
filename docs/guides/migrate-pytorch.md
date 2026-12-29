# Coming from a PyTorch DataLoader { #coming-from-torch-dataloader }

If you train with a PyTorch `DataLoader`, you can keep your model, loss function and optimiser.
Start by loading the same images with both libraries. Check which samples reach the model, then
[measure how much time it spends waiting for data](#where-to-start-and-when-to-stop).

## Load the same images two ways { #the-same-recipe-twice }

Use the 256 JPEGs and the `data/ds` index from [Read your first batch](../getting-started/first-pipeline.md).
These examples need PyTorch, torchvision and a CUDA GPU. Save each example as a Python file and run
it from the directory that contains `data/` so the PyTorch workers can import the script.

### Load a folder with torchvision

`ImageFolder` assigns a class to each image from its parent directory. Each time the loader reads an
image, it takes a random crop, optionally flips it and adjusts its colours. The loop prints statistics
for the last batch and counts labels across the whole epoch.

```python
--8<-- "snippets/migrate_pytorch_torch.py"
```

```text
256 samples, 4 steps per epoch; ['cat', 'dog', 'fox', 'owl']
epoch 0 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.06 std 1.18 labels [64, 64, 64, 64]
epoch 1 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.25 std 1.22 labels [64, 64, 64, 64]
```

### Load the same images with Forebay

The index already records the file paths and class labels. The plan chooses the samples for each
step, and the pipeline turns them into tensors. Set `last=forebay.Last.DROP` to match `drop_last=True`.
Here 256 images divide evenly into batches of 64, so you would only see the difference on another
dataset or with a different batch size.

```python
--8<-- "snippets/migrate_pytorch_forebay.py"
```

```text
4 steps per epoch; ['cat', 'dog', 'fox', 'owl']
epoch 0 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.17 std 1.11 labels [64, 64, 64, 64]
epoch 1 (64, 3, 64, 64) torch.float32 cuda:0 mean 0.05 std 1.13 labels [64, 64, 64, 64]
batch keys: ['crop', 'draw', 'epoch', 'failures', 'flip', 'image', 'label', 'position', 'row']
```

Both loops deliver four batches per epoch, with 64 images of each class over the full pass.
The final batch has the same shape, dtype and device in both runs. Its mean and standard deviation
can differ. Each library uses its own [random draws](../concepts/randomness.md) for shuffling and
augmentation, even with the same seed.

## Adapt your training loop { #what-corresponds-to-what }

In the training loop, replace `for images, labels in loader` with `for step, batch in pipe.epoch(epoch)`.
Pass `batch["image"]` and `batch["label"]` straight to the model and loss function. Both tensors
are already on the device you passed to `.to_torch()`. Use `batch["row"]` to look up the
[original samples](../concepts/model.md#what-a-batch-contains).

| In PyTorch | In Forebay |
|---|---|
| `ImageFolder` | [Index the files](ingest.md#files-and-folders) with `fields_from_path=forebay.index.IMAGE_FOLDER`. |
| `Dataset.__getitem__` | [Choose a source](#dataset-and-__getitem__) for each column you need. `ds[i]` gives you the record before decoding. |
| `shuffle`, `sampler`, `DistributedSampler` | Set the [sampling options](#samplers-shuffling-epochs) on `forebay.Plan`. |
| `transforms.Compose` and `ToTensor` | Pass the [transforms](#transforms) to `.transform()` in order. The pipeline scales pixels to `[0, 1]` before `Normalize` applies the mean and standard deviation. |
| `len(loader)` and `sampler.set_epoch(e)` | `plan.steps(e)` gives the length of epoch `e`. `pipe.epoch(e)` iterates over it. |
| A loader passed to a trainer | [`forebay.Epochs(pipe)`](trainers.md) supports `len` and `set_epoch`. |
| A checkpoint partway through an epoch | [Save and restore](#resume) the pipeline state alongside the model and optimiser. |

See [DataLoader arguments](#dataloader-arguments) for individual settings, including batch size,
collation and prefetching.

## What can the loader know before this step?

A seeded sampler can tell you that the next batch needs indices 52, 47, 44 and 43. Can indices 43 and 44
share one read? With a typical map-style PyTorch `Dataset`, the file lookup happens inside `__getitem__(i)`.
The `DataLoader` can prefetch batches, but the indices alone tell it nothing about adjacent bytes.

A dataset that implements `__getitems__(indices)` can combine reads within a batch. If you already have a
bulk reader, include it in your baseline. Forebay puts the file lookup in a [manifest](../concepts/manifest.md)
and the order in a [plan](../concepts/model.md). This lets the scheduler see byte ranges across upcoming
batches before calling any decoder.

Consider four images in one batch. The table shows how many requests the loader would make
for two storage layouts and two shuffle settings. The times assume one request at a time,
25 ms per request and a transfer rate of 1 GB/s.

| Storage | Shuffle | Rows in step 0 | Requests | Estimated time |
|---|---|---|---|---|
| One packed file | `Shuffle.GLOBAL` | 52, 47, 44, 43 | 3 | 75 ms |
| One packed file | `Runs(4)` | 58, 56, 57, 59 | 1 | 25 ms |
| One file per image | `Shuffle.GLOBAL` | 243, 133, 160, 91 | 4 | 100 ms |
| One file per image | `Runs(4)` | 210, 208, 209, 211 | 4 | 100 ms |

<details markdown="1">
<summary>Inspect the byte ranges and reproduce the estimates</summary>

This script uses PyArrow to inspect a packed dataset and compares it with the images in
`data/ds`. It creates or replaces `data/packed`. Once the index is ready, the planner can
estimate the reads from the metadata alone.

```python
--8<-- "snippets/migrate_trace.py"
```

</details>

In the packed file, rows 43 and 44 lie next to each other. Forebay can fetch both in one request,
so four images need three requests. With [`forebay.Runs(4)`][forebay.Runs], all four rows lie
together. One request fetches the whole batch, and the [estimated time][forebay.plan_view.PlanView.estimate]
falls from 75 ms to 25 ms.

With one file per image, both orders cost four requests. Planning lets Forebay start those reads
while the model trains on earlier batches. To reduce the number of requests, you can
[store images that you read together in the same file](../concepts/priming.md).

## Where to start, and when to stop

Time a training run with your current loader first. If the model rarely waits for a batch, a faster
loader is unlikely to shorten the run. If it does wait, try one change at a time.

1. **Keep the data where it is.** [Index the files, shards or table](ingest.md) and retain a stable ID
   for each sample. Keep custom decoding in a [`forebay.Python`][forebay.Python] source and batch
   processing in [`.map`][forebay.Pipeline.map].
2. **Check what reaches the model.** Compare IDs, labels, shapes, the last batch of an epoch and the
   first batch after a restart. Check deterministic outputs directly. For random transforms, compare
   the distribution of crops or colours over many samples.
3. **Measure again with the model running.** Call [`explain()`](../concepts/explain.md) to see how
   long the model waits. If Python processing dominates, try a native transform. If many small reads
   dominate, inspect [the plan](plan-view.md) and try [priming](../concepts/priming.md) a subset.

If your `Dataset` builds samples that an index cannot describe, you can
[convert the samples once](custom-loaders.md#convert-an-existing-loader). Allow space for a copy.
Move random transforms out of `__getitem__` before conversion, or every epoch will see the same
random crop. The converter checks only the first few samples for randomness. Check later records too.

Keep your current sampler if the model chooses the next sample during an epoch. Forebay can use
[feedback from training](../concepts/sampling.md#sampling-steered-by-training) between epochs.

### Does a conversion pay for itself?

Divide extra preparation time by time saved per training pass. Measure both passes with the model running.
If the time saved is zero or negative, conversion has no payback.

For [MNIST](../examples/mnist_from_loader.md), `from_loader` wrote 60,000 images in 4.32 s (52 MB).
At the [measured training rates](../performance/pytorch.md#throughput-and-the-trainers-wait) on a Ryzen 5 3600 with an RTX 2060 SUPER,
Forebay takes about 2.53 s per 60,000 samples. The estimates use unrounded steady-state rates and exclude
startup.

| torch loader | time per pass | saved per pass | passes to break even |
|---|---|---|---|
| 0 workers | 8.32 s | 5.78 s | 0.75 |
| 1 worker (the example's setting) | 7.43 s | 4.90 s | 0.88 |
| 2 workers | 4.04 s | 1.51 s | 2.87 |
| 4 workers | 2.77 s | 0.24 s | 18.4 |
| 6 workers | 2.77 s | 0.23 s | 18.4 |
| 8 workers | 2.80 s | 0.27 s | 16.2 |

**Tune the existing loader first.** With one worker, the conversion pays back within the first pass.
With four workers, the reference takes 2.77 s per pass. The small remaining saving would take about
18 passes to cover the conversion, more than the example's 14 epochs.

The image workload needs only an in-place index. Building it took 1.3 s. At steady state, Forebay
saved about 1.4 s per 14,848 images against the fastest torch training run.

### Language models and fine-tuning

For [supervised fine-tuning](language-models.md#supervised-fine-tuning), first check that the same
tokens contribute to the loss. Compare token IDs, shifted labels and loss masks with your existing
collator. Include a prompt whose last word can merge with the response, a truncated answer and a
partial batch. When you pack several documents into one row, also check which tokens can attend
to one another.

The [TRL example](../examples/sft_trl.md) compares Forebay with the loader in TRL's `SFTTrainer`.
The loaders differ in padding, packing and how they tokenize the prompt boundary. For a training
comparison, count supervised targets per second through the model and include preparation time.

## Compare training speed and memory use { #worker-processes-against-forebay-measured }

<a id="throughput-and-the-trainers-wait"></a>
<a id="memory"></a>

On a Ryzen 5 3600 with an RTX 2060 SUPER, the fastest PyTorch configuration trained ResNet-18
at 1,179 images/s. Forebay trained at 1,273 images/s. The [worker comparison](../performance/pytorch.md)
shows how the time spent waiting for batches and [memory use](../performance/pytorch.md#memory)
varied with the number of workers.

<a id="do-the-batches-depend-on-the-worker-count"></a>
<a id="resume-in-the-middle-of-an-epoch"></a>

If you need to reproduce individual crops, see what happened when the loaders
[changed worker counts](../performance/pytorch.md#do-the-batches-depend-on-the-worker-count)
and [resumed from a checkpoint](../performance/pytorch.md#resume-in-the-middle-of-an-epoch).

<a id="where-the-dataloader-is-enough"></a>
<a id="why-forebay-does-not-run-a-dataset-each-epoch"></a>

The results also explain [when to keep a DataLoader](../performance/pytorch.md#where-the-dataloader-is-enough)
and [why Forebay indexes the data up front](../performance/pytorch.md#why-forebay-does-not-run-a-dataset-each-epoch).

## DataLoader arguments

On one GPU, use the same batch size in both loaders. With `DistributedSampler`, PyTorch takes a
batch size per rank. Forebay takes the total across ranks. For example, four ranks reading 32
images each need `global_batch_size=128`.

| `DataLoader` argument | Forebay setting |
|---|---|
| `dataset` | Pass a [`Dataset`][forebay.Dataset] or [`Pack`][forebay.Pack] to `Plan`. |
| `batch_size` | Set `global_batch_size` to a multiple of `world_size`. |
| `shuffle` | Use `forebay.Shuffle.GLOBAL` (the default) or `forebay.Shuffle.NONE` for storage order. See [Shuffling and IO cost](../concepts/shuffle.md). |
| `sampler`, `batch_sampler` | Set [sampling options](../concepts/sampling.md) such as `where`, `weights`, `batching`, `shuffle`, `units` and `epoch_size`. |
| `drop_last` | Use `forebay.Last.DROP` for `True` or `forebay.Last.PARTIAL` for `False`. The default of a shuffled plan, `forebay.Last.WRAP`, fills the [last batch](#samplers-shuffling-epochs) from the next epoch. |
| `collate_fn` | Choose the [batch layout](#batches-and-collate) with the sources, pass `collate=` to `forebay.Python` or use `.map` on the batch. |
| `generator` | Set `seed` on the plan. |
| `num_workers` | Set `threads` on [`forebay.tuning.Loader`][forebay.tuning.Loader]. The default uses the CPU cores available to the process. |
| `prefetch_factor` | `lookahead` controls how many batches to plan and read ahead. `max_batches_out` limits how many finished batches to hold. |
| `pin_memory` | Forebay manages pinned buffers internally. |
| `persistent_workers`, `worker_init_fn`, `multiprocessing_context` | Forebay uses threads in the training process. |
| `timeout` | No equivalent. |

## Dataset and `__getitem__`

In a map-style PyTorch dataset, `__getitem__(i)` can both find a sample and decode it.
Forebay separates those jobs. The [manifest](../concepts/manifest.md) records where to find
the bytes for row `i` and stores fields such as labels and captions. The pipeline's sources
read and decode the bytes.

| What `__getitem__` does | How to do it in Forebay |
|---|---|
| Opens and decodes an image | Index the folder with `forebay.index.files`. Read the images with `forebay.Image()`. |
| Looks up labels in a table | [Index the table](ingest.md#a-table-of-files-and-byte-ranges) and read the columns with `forebay.Fields`. |
| Reads a pair of images or several camera views | Put the files in one row with a `forebay.index.File()` column for each view. Give each column a source. |
| Reads clips, audio or tensors | Choose the plan's units and a matching source for [video](video.md), [audio](audio.md), tensors or 3D patches. |
| Calls a Python library to decode bytes | Pass your function to [`forebay.Python`][forebay.Python]. |
| Generates or joins samples that an index cannot describe | [Convert deterministic samples once](custom-loaders.md#convert-an-existing-loader) with [`forebay.ingest.from_loader`][forebay.ingest.from_loader]. |

If you already have a Python decoder, try it as a [`forebay.Python`][forebay.Python] source.
Forebay reads the bytes ahead of time, passes them to your function as views in a dictionary
and collates the results. The following example uses the same decoding function in both loaders.

```python
--8<-- "snippets/migrate_pytorch_dataset.py"
```

```text
torch  : {'img': ((32, 32, 32, 3), 'torch.uint8'), 'label': ((32,), 'torch.int64')}
forebay: {'img': ((32, 32, 32, 3), 'torch.uint8', 'cuda'), 'label': ((32,), 'torch.int64', 'cuda')}
```

The PyTorch example opens each file by path. In `get`, `sample["image"]` is a read-only
view of bytes that Forebay has already fetched. Call `bytes(sample["image"])` to keep a copy.
`forebay.Fields("label")` makes the label available in the same dictionary. The batch stays
on the host unless you specify a device.

If your function uses randomness, draw from `sample["draw"]` with
`forebay.random.uniform(draw, op, k)`. The key stays the same when you change the thread
count, redistribute work across GPUs or resume from a checkpoint.

The function runs in threads. Code that releases Python's global interpreter lock, such as
Pillow decoding, can run in parallel. Check `explain()` before increasing the thread count
in `forebay.tuning.Python`. For expensive Python code, consider a built-in source or
[a custom kernel](kernels.md#which-to-use).

For data in a database or in memory, you can index a table of sample IDs. Use `sample["row"]`
in your function to look up the corresponding sample.

## Samplers, shuffling, epochs

A PyTorch sampler yields indices in sequence. A Forebay plan can tell you which samples belong
to any step without visiting earlier steps. To change the order, set the sampling options on the
plan. To iterate over a particular epoch, pass its number to `pipe.epoch(e)`.

| torch | Forebay |
|---|---|
| `shuffle=True`, a new order per epoch via `sampler.set_epoch(e)` | the default; every epoch is another permutation, a function of `(seed, epoch)`: nothing to call |
| `shuffle=False` | `Plan(shuffle=forebay.Shuffle.NONE)`: storage order every epoch |
| `DistributedSampler(num_replicas, rank)` | `Plan(world_size=size, rank=rank)`; each rank reads a contiguous `global_batch_size // world_size` slice of every global batch ([Multi-GPU](multi-gpu.md)) |
| `Subset`, `random_split`, filtering | `Plan(where="split == 'train'")` over a column, or index separate datasets |
| a seeded `Generator` | `Plan(seed=)` |
| `len(loader)` | `plan.steps(e)`, `plan.epoch_bounds(e)`; `len(forebay.Epochs(pipe))` |
| one pass over the data | `for step, batch in pipe.epoch(e)` |
| `for images, labels in loader` | `for step, batch in pipe.epoch(e)`, then `batch["image"]`, `batch["label"]` |
| `for epoch: for batch in loader` | one `pipe.epoch(e)` per epoch; or `pipe.steps()`, which never ends |

```python
--8<-- "snippets/migrate_pytorch_sampler.py"
```

```text
epoch 0 and 1: same rows True | different order True
Shuffle.NONE: epoch 0 == epoch 1 == [0, 1, 2] ... True
global batch 64 on 2 ranks: slices of 32 == the 1-rank batch: True
forebay.Last.WRAP: step sizes [100, 100, 100, 100] | epochs of step 2 [0, 1]
forebay.Last.DROP: step sizes [100, 100, 100, 100] | epochs of step 2 [1]
forebay.Last.PARTIAL: step sizes [100, 100, 56, 100] | epochs of step 2 [0]
```

[`plan.view`][forebay.Plan.view] shows which rows each step will read without loading the
samples. Try [comparing shuffles](plan-view.md) this way before training.

**What happens to the last 56 images?** With 256 images and batches of 100, two full steps
leave 56 images in epoch 0. Look at step 2 in the output.

| `last` | What step 2 contains |
|---|---|
| `forebay.Last.WRAP` (default when shuffled) | The remaining 56 images and the first 44 from epoch 1 |
| `forebay.Last.DROP` | The first 100 images from epoch 1, as with `drop_last=True` |
| `forebay.Last.PARTIAL` | The remaining 56 images, as with `drop_last=False`; the default with `Shuffle.NONE` |

Use `PARTIAL` for evaluation to count each image once. On the last step some ranks can receive
fewer images or none. The [distributed training example](../examples/train.md#the-same-loop-under-torchrun-ddp)
shows how to count predictions across ranks.

**How do ranks share a batch?** PyTorch's `DistributedSampler` deals out indices in turn
and can repeat samples to give each rank the same count. Forebay gives each rank a contiguous
slice of the global batch. Choose a global batch size divisible by the world size. With a fixed
global batch size, the sequence of global batches stays the same if you
[resume on a different number of GPUs](#resume). Budget-based batching has separate restrictions.

**When does the loop stop?** `pipe.epoch(e)` starts a fresh iteration for one epoch.
`pipe.steps()` keeps the sources running across epochs until you break out
of the loop. A pipeline itself is not iterable, so a loop always says which of the two it means. Use `plan.epoch_bounds(e)` to decide when to run validation.

### `WeightedRandomSampler`

`WeightedRandomSampler(weights, num_samples, replacement=True)` draws i.i.d. from a weight per sample. A
plan instead holds the *expected uses per epoch* of each row and spreads them over the epoch. Its weights
come from a term over attributes rather than a per-sample list:

```python
--8<-- "snippets/migrate_pytorch_weighted.py"
```

```text
WeightedRandomSampler   [97, 107, 101, 95]
Balance('kind')          [100, 100, 100, 100]
Balance('kind', 0.5)     [174, 112, 79, 35]
RepeatFactor('kind',0.2) [240, 100, 64, 28]
```

The rows are the class counts of one epoch of 400 samples. As stored, the epoch holds 240 cats, 100 dogs,
50 foxes and 10 owls.

- `forebay.Balance("kind")` is `1 / count` weighting, which draws every class equally often: here exactly
  100 each, where torch's i.i.d. draws scatter around 100. Its `alpha` interpolates toward the stored
  proportions.
- `forebay.RepeatFactor` is detectron2's LVIS repeat-factor sampling.
- `forebay.Weight("quality")` uses a numeric column as the weight.

Terms multiply. When weights are given, `epoch_size=` sets the number of uses, like torch's `num_samples`.
Rarely drawn rows are re-read, so over a remote store, use a window plan to serve repeats from a resident
pool ([Sampling and balance](../concepts/sampling.md)).

## Batches and collate

In PyTorch, `collate_fn` combines individual samples. Forebay's built-in sources produce
batches directly. For example, `forebay.Image()` gives you `batch["image"]` and
[`forebay.Fields("label")`][forebay.Fields] adds `batch["label"]`.

Use [sizing transforms](images.md#sizing-and-cropping) to give images a common shape.
For audio, you can [group recordings by duration](audio.md) with `forebay.Budget`.
If a custom Python source needs its own way of combining samples, pass `collate=` to
`forebay.Python`. For work on an entire batch, `.map(fn)` passes the batch dictionary
to your function and runs GPU operations on a side stream.

!!! warning "Random torchvision transforms on a batch"
    A torchvision v2 transform draws one set of parameters for a batched tensor.
    Calling `RandomResizedCrop` in `.map` gives every image the same crop. To draw a
    different crop for each image, use Forebay's [transforms](augment.md) or a
    [custom kernel](kernels.md).

## Workers, prefetch, determinism

Native threads read and decode samples while the planner looks `lookahead` batches ahead.
Forebay holds up to `max_batches_out` finished batches and signals your CUDA stream when
each one is ready. See [Threads, lookahead and the hand-over](../concepts/model.md#threads-lookahead-and-the-hand-over)
for how these settings work together.

Changing the number of torch workers can change which generator supplies each sample's random draws.
Forebay's built-in transforms use the sample's draw key and the operation. This example checks that
changing thread and prefetch settings preserves both rows and pixels.

```python
--8<-- "snippets/migrate_pytorch_workers.py"
```

```text
3 steps: the same rows and pixels with threads=2 lookahead=2 and threads=8 lookahead=8
Tuning(loader.threads=4, loader.lookahead=6, image.staging_buffers=8)
```

The [worker comparison](../performance/pytorch.md#do-the-batches-depend-on-the-worker-count)
runs the same check with a PyTorch `DataLoader` and up to eight workers.
[`forebay.tune(pipe)`](../concepts/tuning.md) tries different thread and I/O settings on
your machine and saves a profile. See [Choosing settings](../concepts/performance.md) for
configurations with several GPUs per machine.

## Resume

With a plain `DataLoader`, one way to resume is to recreate the epoch and skip the batches already trained on.
A stateful sampler or `torchdata`'s `StatefulDataLoader` can save progress instead. Check how your transforms
restore their randomness. [The resume comparison](../performance/pytorch.md#resume-in-the-middle-of-an-epoch) tests both approaches
against Forebay. Save the pipeline state alongside the model and optimizer.

```python
torch.save(
    {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "data": pipe.state_dict(),
    },
    "ckpt.pt",
)

# Restore all three before starting the next iteration.
state = torch.load("ckpt.pt")
model.load_state_dict(state["model"])
optimizer.load_state_dict(state["optimizer"])
pipe.load_state_dict(state["data"])
```

`state_dict()` is a plain dict. It holds the next step, the position in this rank's stream, the
data-parallel layout, and a fingerprint of the plan that `load_state_dict` checks. The augmentation draws
are keyed to the samples' draw keys, so the resumed run sees the same batches as the uninterrupted one
([Exact resume](../concepts/model.md#exact-resume)). Save the state at the same training step as the model.
Each new iteration starts at the loaded resume point.

What resumes where depends on the plan and the rank layout:

| saved on, loaded on | plan | resumes |
|---|---|---|
| the same world size | any | exactly, at the saved position in this rank's stream (after skipped unreadable items too) |
| another world size | any other: shuffles, weights, windows, fixed-size duration buckets, tokens | at the saved global step: the global batches are the same on any world size, and each rank takes its slice |
| another world size | audio [`forebay.Budget`][forebay.Budget] | refused: `load_state_dict` raises `ValueError` |

A budget's batches depend on the world size. Each rank's batch holds at most `global_batch_size // world_size`
clips, and a step takes one budgeted batch per rank. With twelve 250 ms clips in order, a global batch of 12
and `Budget(seconds=0.5)`, two ranks deliver clips [0, 1] and [2, 3] at step 0; one rank delivers [0, 1] at
step 0 and [2, 3] at step 1. Step 1 on one rank would repeat [2, 3] rather than continue at clip 4, so the state
is refused there. Resume such a run on the world size it was saved on.

Resuming is deterministic replay of the plan, which is not always a constant-time seek. A plain plan computes
step `s`'s items directly. Duration buckets and budgets group items by scanning the stream in order, so their
resume replays that scan from step 0 to the saved step. The replay is planning only, with no reads, but its
time grows with the step.

The batches repeat exactly only as far as their draws come from Forebay. Built-in transforms draw from each
sample's draw key. A `forebay.Python(fn)` source or `.map(fn)` that draws from Python's `random`, NumPy's or torch's global
generator, or from state kept between calls (a counter, a cache, an RNG held by the function), gets other
draws after a resume, and other draws on another thread count, because Forebay runs a `forebay.Python` source on several
threads in no fixed order. Draw from `sample["draw"]` or `batch["draw"]` with `forebay.random.uniform(draw,
op, k)` and keep the function free of state that carries from one call to the next.

## Transforms

Forebay's image ops run on the GPU, on the whole batch, after decode; the crop runs during decode. The
table maps the common ones. "Same" means that the op's docstring states those semantics, and that the op is
checked against the library's own functional implementation. `forebay.augment.reference` is the oracle that
the fused path must match ([Transforms](augment.md#the-op-catalogue)). "Closest" means a comparable op
that was not compared parameter by parameter. The draws always come from Forebay, not from the library's
RNG. The parameters are in the [API reference](../reference/augment.md).

| from | Forebay | exactness |
|---|---|---|
| torchvision `RandomResizedCrop(size, scale, ratio)` | `forebay.RandomResizedCrop(size, scale=, ratio=)` | same distribution of boxes; PIL's antialiased bilinear (or `interpolation=forebay.Interpolation.BICUBIC`, its bicubic) |
| `Resize(n)` + `CenterCrop(m)` | `forebay.Resize(n)`, `forebay.CenterCrop(m)` | same region, up to rounding: Forebay centres the crop exactly, while torchvision rounds the resized size and the crop offset to whole pixels, so the two crops can sit up to half an output pixel apart |
| `Resize((h, w))` | `forebay.Resize((h, w))` | squashes; `fit=forebay.Fit.CONTAIN` keeps the aspect with black bars |
| `RandomHorizontalFlip`, `RandomVerticalFlip` | `forebay.HFlip`, `forebay.VFlip` (an `HFlip` right after a `RandomResizedCrop` runs in the decoder) | same |
| `ColorJitter` | `forebay.ColorJitter` | same as v2 on tensors (functional arithmetic, per-sample random order); v1 on PIL images rounds each step to whole levels, about one level away |
| `RandomGrayscale` | `forebay.RandomGrayscale` | same |
| `Grayscale()` | `forebay.Grayscale()`, after the colour transforms; without colour transforms, `forebay.Image(pixels=forebay.Pixels(channels=1))` | same; `Pixels(channels=1)` rounds to whole levels as Pillow does, and reads a JPEG's stored brightness |
| `GaussianBlur` | `forebay.GaussianBlur` | same |
| `RandomAffine`, `RandomRotation` | `forebay.RandomAffine` (rotation, translation, scale, shear) | same (uniform) |
| `Normalize` | `forebay.Normalize` (`bgr=True` writes BGR) | same |
| `RandomErasing` | `forebay.RandomErasing` | same (timm's `const` / `rand` / `pixel` modes) |
| `ToTensor`, `ConvertImageDtype` | `.transform(..., dtype=torch.float32)` writes `[0, 1]`. `Normalize` writes `float32` without it; chains without `Normalize` or `dtype=` keep `uint8` (computing internally in `float32`) | |
| v2 `MixUp`, `CutMix` | [`.mixup(forebay.Mixup(...))`][forebay.Pipeline.mixup] | timm's `Mixup` semantics (Beta draws, soft `batch["target"]`), not v2's `MixUp` / `CutMix` classes; the local batch must be even |
| `RandomSolarize` | `forebay.RandomSolarize` | same; the values before it are not rounded to `uint8` |
| several transforms of one image, as DINO's multi-crop | one `forebay.Image(name=, random_group=)` of the same column per crop, each with its own `.transform(..., columns=[name])` | the image is read and decoded once |
| BEiT, iBOT and DINOv2 block masks | [`.block_masks(forebay.BlockMasks(...))`][forebay.Pipeline.block_masks] | same rule; the ratio and whether to mask are drawn per image |
| `RandomAdjustSharpness`, `RandomPosterize`, `RandomEqualize`, `RandomAutocontrast` | only inside `forebay.RandAugment`'s timm op set | not standalone |
| `RandAugment` (torchvision) | `forebay.RandAugment` | timm's `rand-m9-mstd0.5-inc1`, not torchvision's op set |
| `AutoAugment`, `TrivialAugmentWide`, `AugMix` | none | `.map`, a kernel, or a `forebay.Python` source with the torchvision transform on CPU |
| `RandomCrop` | [`forebay.RandomCrop`][forebay.RandomCrop] | on images of one size, without padding; `forebay.RandomScale` before it scales them |
| `RandomPerspective`, `ElasticTransform`, `RandomIoUCrop`, `SanitizeBoundingBoxes` | none | boxes and points follow the geometry but are not clipped or dropped |
| `Lambda`, custom `nn.Module` transform | [`.map`][forebay.Pipeline.map] (batch, torch) or [`.kernel`][forebay.Pipeline.kernel] (Triton) | [Custom kernels and .map](kernels.md) |
| timm `RandAugment('rand-m9-mstd0.5-inc1')` | `forebay.RandAugment(m=9, mstd=0.5)` | same, except bilinear only (timm picks bilinear or bicubic per op) |
| timm `RandomErasing(mode='pixel')`, `Mixup` / `CutMix` | `forebay.RandomErasing(mode=forebay.EraseMode.PIXEL)`, `forebay.Mixup(...)` | same |
| timm `Resize(crop_pct)` + `CenterCrop` (eval) | `forebay.Resize(int(size / crop_pct))`, `forebay.CenterCrop(size)` | same region, up to the rounding above |
| albumentations `HorizontalFlip`, `VerticalFlip`, `Affine` / `ShiftScaleRotate`, `ColorJitter`, `ToGray`, `GaussianBlur`, `Blur`, `RandomGamma`, `GaussNoise`, `CoarseDropout`, `Normalize` | `HFlip`, `VFlip`, `RandomAffine`, `ColorJitter`, `RandomGrayscale`, `GaussianBlur`, `BoxBlur`, `RandomGamma`, `RandomNoise`, `Occlude`, `Normalize` | closest, per op; `Blur` / `BoxBlur` reflect-101 as OpenCV |
| albumentations masks, bboxes, keypoints (`additional_targets`) | `role=` and `belongs_to=` on the source, or `.map(fn, targets={key: forebay.Target(forebay.Role..., belongs_to="image")})` | masks (nearest), boxes, points, depth, flow and camera matrices follow the geometry by role |
| albumentations anything else (`CLAHE`, `GridDistortion`, `MotionBlur`, `ImageCompression`, `RandomBrightnessContrast`, ...) | none | `ColorJitter(brightness=, contrast=)` is the nearest to `RandomBrightnessContrast`; the rest are a kernel or `.map` |

Ops apply in one fixed order: geometric, `RandAugment`, colour, blur, noise, `Normalize`, erasing and
occlusion. Listing them out of order is an error. A `Compose` that puts a colour op before a flip or an
affine cannot be written that way, because the geometric op runs first. The [zoo](../examples/index.md)
pipelines are checked to deliver the same batches as their original loaders.

## What has no Forebay equivalent

- **A `Dataset` object you index in Python at run time.** `ds[i]` on a `forebay.Dataset` returns the row's
  manifest record, not decoded data. There is no `random_split` over objects, and no `ConcatDataset` of
  arbitrary classes. A dataset is a manifest built once. `forebay.Python` calls
  your code per sample, but each sample must be addressable by a row of the manifest.
- **`IterableDataset` and unbounded streams.** The plan needs the sample count and positions, so a source
  is indexed first. WebDataset shards, TFRecord files and JSONL files are indexed in place
  ([Getting data in](ingest.md)). A generator that produces samples on the fly, or a stream of unknown
  length, has no source.
- **Custom Python samplers and `batch_sampler`.** The order comes from the plan's arguments: the shuffle
  mode, filters, weights, rules, units and windows. The plan is fixed ahead of the step, so a sampler that
  needs state from the training loop, such as online hard example mining or curriculum learning by loss,
  cannot steer it within an epoch. Between epochs it can: build each epoch's `Plan` with weights from what
  the epoch before measured ([Sampling steered by training](../concepts/sampling.md#sampling-steered-by-training)
  has a working example), or update a filter or weights over [annotations](annotations.md) between runs.
- **`drop_last`.** Use `Plan(last=forebay.Last.DROP)` or `forebay.Last.PARTIAL`. A shuffled plan carries the
  last step into the next epoch ([above](#samplers-shuffling-epochs)).
- **Per-batch collate functions for built-in sources**, `worker_init_fn`, `get_worker_info`, `timeout` and
  `multiprocessing_context`. There are no worker processes.
- **Ops not in the table.** These include `AutoAugment`, `TrivialAugment`, `AugMix`, elastic and optical
  distortions, and 3D augmentation ops. Volumes come through [`forebay.Patches`](augment.md#patches-of-volumes-3d) without
  them.
- **Arbitrary decoders.** The sources decode JPEG, PNG, WebP, AVIF, TIFF, JPEG 2000, FBZC, H.264, HEVC, AV1, VP9,
  VP8, MPEG-4 Part 2, FLAC, WAV, AAC and raw tensors ([Getting data in](ingest.md#blobs-codecs-and-kinds)). Other formats are `OPAQUE` bytes for
  `forebay.Bytes` or `forebay.Python`.
- **Sharing a loaded dataset between runs.** Pipelines share nothing in memory, so two pipelines over one
  dataset each read and decode it
  ([Choosing settings](../concepts/performance.md#several-models-or-experiments-per-gpu)).
