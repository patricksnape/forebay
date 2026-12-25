# Comparing Forebay with a PyTorch DataLoader

How much does a faster loader shorten a training run? On a Ryzen 5 3600 with an RTX 2060 SUPER,
Forebay delivered 12 times as many images per second as the fastest PyTorch loader in isolation.
With ResNet-18 training on those images, throughput rose by 8%. For MNIST, tuning the PyTorch
worker count left too little time to recover the cost of conversion in 14 epochs.

The runs compare whole pipelines. The decoder and the device that runs the transforms change along
with the loader. To see the effect of the worker count alone, compare the PyTorch rows for each
workload.

## Test setup

The machine had a Ryzen 5 3600 (6 cores, 12 threads), 32 GB of RAM, an RTX 2060 SUPER (8 GB) and a
Crucial MX500 SATA SSD. The data was in the page cache. Both workloads come from the
[loader zoo](../examples/index.md).

| | `image` | `mnist` |
|---|---|---|
| data | ImageNet-500/100's train folder: 14,959 JPEGs, at most 500 px on the longer side | MNIST's 60,000 training images |
| torch loader | [image_cls_timm](../examples/image_cls_timm.md)'s timm transform in an `ImageFolder`: bicubic `RandomResizedCrop(224)`, flip, RandAugment m9, `Normalize` and `RandomErasing(0.25)`, in batches of 256 float32 images (154 MB) | [mnist_from_loader](../examples/mnist_from_loader.md)'s PyTorch example: torchvision's `MNIST` with `ToTensor` and `Normalize`, in batches of 64 |
| `DataLoader` settings | shuffled, `pin_memory=True`, `drop_last=True`; with workers, `persistent_workers=True` and `prefetch_factor=4`, as the zoo's benchmark sets them | shuffled, `pin_memory=True`; with workers, `persistent_workers=True` and `prefetch_factor=2` |
| Forebay | the zoo pipeline without Mixup, on the folder indexed in place | the zoo pipeline, on the dataset `from_loader` wrote |
| training step | ResNet-18, channels-last, fp16 autocast, SGD: 1,317 samples/s on a batch already on the GPU | the example's network with Adadelta: 28,829 samples/s on a batch already on the GPU |

**Epoch boundaries.** These runs used Forebay's default `Last.WRAP`, which fills the last batch from the
next epoch. The torch image loader drops 111 images per epoch. A `DataLoader`'s queue also drains when an epoch ends,
which 58 batches would count far more often than a full-size dataset does, so its training runs have epochs of 50 passes
over the images. The torch MNIST loader ends with 32 images.
The rates below measure samples per second over continuous iteration. For matching epoch coverage in a
new comparison, set `last=forebay.Last.DROP` on the image plan and `last=forebay.Last.PARTIAL` on the MNIST
plan. Check the [last batch](../guides/migrate-pytorch.md#samplers-shuffling-epochs) before comparing losses.

**Method.** Each timed configuration ran three times in fresh processes. Tables show medians and, in
parentheses, the range across runs. After 10 warm-up batches or 10 seconds, each run timed at least
20 seconds and 10 batches. Memory sampling covered at least one epoch. The runs used Python 3.12.16,
torch 2.14.1+cu130 and the `fork` start method on Linux. Processes could use all 12 logical CPUs under
a 14 GiB cgroup memory limit, with `RLIMIT_MEMLOCK` at 8 MiB.

**Reading the tables.** “Alone” and “first batch” come from the loader-only runs. First batch includes
loader construction. The remaining columns come from training with a loss readout every step.
“Trainer waits” is the fraction of wall time the host spends in `next()`. It includes submitting
nonblocking GPU copies. Transfers can finish after the call returns, so this percentage cannot tell
you how long the GPU was idle. The p99 column measures the same host wait per batch.

To reproduce, use the dataset paths in `bench/migrate/workers.py` and run
`python bench/migrate/workers.py sweep image`, then `python bench/migrate/workers.py report image`.
Repeat with `mnist`.

## Throughput and the trainer's wait

### Image classification

Compare the two columns that report images per second. The fastest PyTorch configuration
used eight workers when the loader ran alone and six when it trained ResNet-18.

| loader | alone | first batch | with ResNet-18 | trainer waits | host wait (p99) |
|---|---|---|---|---|---|
| torch, 0 workers | 280 (279 to 296) | 2.3 s | 225 (222 to 241) | 81% of the time | 981 ms |
| torch, 1 worker | 268 (267 to 272) | 2.5 s | 264 (264 to 266) | 78% | 808 ms |
| torch, 2 workers | 526 (516 to 530) | 2.7 s | 524 (520 to 526) | 57% | 618 ms |
| torch, 4 workers | 943 (928 to 946) | 3.0 s | 1,052 (1,043 to 1,098) | 13% | 242 ms |
| torch, 6 workers | 1,258 (1,248 to 1,276) | 3.5 s | 1,179 (1,174 to 1,187) | 0.3% | 3.5 ms |
| torch, 8 workers | 1,363 (1,353 to 1,374) | 4.5 s | 1,166 (1,152 to 1,200) | 0.2% | 2.9 ms |
| Forebay, 1 thread | 2,215 (2,213 to 2,218) | 0.6 s | | | |
| Forebay, 2 threads | 4,326 (4,325 to 4,372) | 0.6 s | | | |
| Forebay, 4 threads | 8,417 (8,348 to 8,474) | 0.5 s | | | |
| Forebay, 6 threads | 12,026 (11,907 to 12,156) | 0.5 s | | | |
| Forebay, 8 threads | 13,928 (13,880 to 14,097) | 0.6 s | | | |
| Forebay, default (12 threads) | 16,664 (16,648 to 16,751) | 0.5 s | 1,273 (1,271 to 1,273) | 0.2% | 2.4 ms |

Forebay decodes JPEG crops at reduced resolution on native threads and runs RandAugment,
normalisation and erasing on the GPU. The PyTorch pipeline applies Pillow and torchvision
transforms to each image in Python. The difference in loader throughput includes all of
these changes.

On a batch already on the GPU, ResNet-18 processes 1,317 images/s. With six workers, the PyTorch
loader keeps up: the trainer waits 0.3% of the time and reaches 1,179 images/s. Forebay reaches 1,273
with the same short waits. The likely reason is the CPU: the worker processes share its six cores with
the training loop, and Forebay [needs less of them](loaders.md#cost). A model that takes longer per step can leave even less room for the loader to
improve training speed.

The worker processes deliver batches in bursts. In the loader-only run with six workers,
the median wait was 0.2 ms, but one wait in twenty lasted over a second. Each worker prepares
a whole batch. Forebay's threads share the work on each batch.

### MNIST

Each image is only 28 × 28 pixels. Look at how little the training rate changes once the
PyTorch loader has four workers.

| loader | alone | first batch | with the network | trainer waits | host wait (p99) |
|---|---|---|---|---|---|
| torch, 0 workers | 9,778 (9,672 to 9,812) | 0.9 s | 7,214 (7,181 to 7,232) | 72% of the time | 6.9 ms |
| torch, 1 worker | 8,313 (8,212 to 8,385) | 1.0 s | 8,071 (7,987 to 8,087) | 64% | 25.4 ms |
| torch, 2 workers | 16,205 (15,545 to 16,311) | 1.0 s | 14,840 (14,812 to 14,879) | 37% | 15.6 ms |
| torch, 4 workers | 28,009 (27,605 to 28,296) | 1.0 s | 21,662 (21,658 to 21,680) | 7% | 0.7 ms |
| torch, 6 workers | 34,801 (34,762 to 34,864) | 1.0 s | 21,670 (21,292 to 21,785) | 7% | 0.4 ms |
| torch, 8 workers | 40,524 (40,336 to 40,648) | 1.1 s | 21,417 (21,050 to 21,518) | 8% | 0.4 ms |
| Forebay, 1 thread | 124,410 (123,831 to 125,686) | 0.25 s | | | |
| Forebay, default (12 threads) | 175,344 (174,900 to 176,463) | 0.25 s | 23,676 (23,621 to 23,918) | 14% | 0.5 ms |

With four to eight workers, PyTorch reached 90–92% of Forebay's training rate. The best
PyTorch run processed 21,670 samples/s and Forebay processed 23,676. With the batch already
on the GPU, the network processed 28,829 samples/s.

At this batch size, the time spent requesting each batch matters. Forebay's `next()` took
about 0.4 ms, or 14% of a 2.7 ms step. The four-worker PyTorch loader took about 0.25 ms.

## Memory

The table reports memory use while training ResNet-18. Proportional set size (PSS) divides
the cost of each shared page among the processes that use it. Summing PSS across the worker
processes and the trainer counts their shared pages once.

| loader | peak PSS of the process tree | of which pinned host memory | shared memory, rise | GPU memory |
|---|---|---|---|---|
| torch, 0 workers | 2.4 GB | 0.5 GB | 0.5 GB | 4.3 GB |
| torch, 2 workers | 2.9 GB | 1.0 GB | 1.2 GB | 4.3 GB |
| torch, 4 workers | 5.5 GB | 3.0 GB | 3.5 GB | 4.3 GB |
| torch, 6 workers | 8.3 GB | 5.8 GB | 6.1 GB | 4.3 GB |
| torch, 8 workers | 10.2 GB | 7.5 GB | 7.7 GB | 4.3 GB |
| Forebay, default | 2.2 GB | 0.2 GB | 0.4 GB | 5.2 GB |

The categories overlap and do not add up. CUDA allocates pinned host memory as shared memory, so the rise in the
machine's shared memory (`Shmem` in `/proc/meminfo`) counts the pinned buffers as well as the workers' batches. The
pinned figure is the peak that torch's caching host allocator held, or what
[`resources()`][forebay.Pipeline.resources] reports for Forebay.

With eight workers and `prefetch_factor=4`, PyTorch can prepare 32 batches of 154 MB each.
A worker builds each batch in shared memory. The pinning thread copies it into pinned memory,
which the PyTorch allocator reserves in blocks of 256 MB. Halving `prefetch_factor` halves
the number of batches the workers prepare ahead of time.

Each worker held about 100 to 180 MB of private pages at the first batch and fewer at the end
of an epoch. Copy-on-write accounted for little growth here. The dataset held a list of
14,959 paths. A dataset containing larger Python objects may behave differently.

Forebay used 1 GB more GPU memory than PyTorch during training. Its fixed host buffers kept
the loader's PSS at 1.3 GB with both one and twelve threads in the loader-only runs.

For MNIST, the PyTorch process tree peaked at 1.29 to 1.38 GB during training with zero to
eight workers. Each worker held 13 to 68 MB of private pages. Forebay peaked at 1.44 GB,
including 96 MB of pinned staging buffers.

## Do the batches depend on the worker count?

The first three batches of `image` were compared across worker counts, sample by sample:

| loader | sample order | augmented pixels |
|---|---|---|
| torch, 0 workers against 1, 2, 4 and 8 | the same | 0 of 768 samples equal |
| torch, 4 workers, two runs | the same | 768 of 768 equal |
| torch with draws keyed by sample, 0 workers against 2 and 8 | the same | 768 of 768 equal |
| Forebay, 1 thread against 2, 8 and 12 | the same | 768 of 768 equal |

The sampler runs in the main process, so the sample order stays fixed. PyTorch seeds each
worker from a base seed and the worker's ID. Changing the number of workers can change
which worker crops a particular image and which random numbers it draws.

In the third row, `__getitem__` seeds the Python, NumPy and PyTorch generators from the
seed and sample index. This reproduces the pixels across worker counts but also gives each
sample the same augmentation every time. Include the epoch and occurrence in the key to
vary the augmentation reproducibly. Forebay assigns a [draw key](../concepts/randomness.md)
to each use of a sample by default.

## Resume in the middle of an epoch

Each loader stopped after 20 full image batches. A fresh loader then produced four batches for comparison
with its own uninterrupted run. The test ran three times. Save time covers `state_dict()` alone.
Resume time includes constructing the loader and hashing the first batch's pixels on the CPU.

| loader | checkpoint | saving it | to first batch verified | next 4 batches |
|---|---|---|---|---|
| torch `DataLoader`, 6 workers: start the epoch again with the same seed and skip 20 batches | none | | 5.0 s | the same samples and pixels |
| torchdata `StatefulDataLoader`, 0 workers | 6,953 bytes | 0.2 ms | 1.0 s | the same samples, other pixels |
| torchdata `StatefulDataLoader`, 6 workers | 7,337 bytes | 0.02 ms | 1.7 s | the same samples, other pixels |
| Forebay `state_dict()` | 1,837 bytes | 0.01 ms | 0.7 s | the same samples and pixels |

- Restarting with the same seed and worker configuration reproduced the pixels here. Replaying the first
  20 batches also repeated their decoding and augmentation.
- `StatefulDataLoader` restored sample order. This dataset did not checkpoint the random generators used
  for augmentation, so the pixels changed. The [keyed example](#do-the-batches-depend-on-the-worker-count)
  shows how to make the draws independent of worker state.
- Forebay restored the step and position. The plan and draw keys reproduced the samples and pixels.

## Where the DataLoader is enough

- **Short training runs.** With 4 to 8 workers, the MNIST reference trained at 90–92% of Forebay's
  rate. [Conversion would take 16 to 18 passes to pay back](../guides/migrate-pytorch.md#does-a-conversion-pay-for-itself).
  The example trains for 14 epochs.
- **Host memory on small samples.** The MNIST reference used 1.29 to 1.38 GB of host memory against
  Forebay's 1.44 GB.
- **Resume without random augmentation.** MNIST's transforms draw nothing. `StatefulDataLoader` reproduced
  the next four batches and reached the first verified batch in 0.04 s with zero workers, against 0.10 s
  for Forebay.
- **Online sampling.** If the model chooses the next examples during an epoch, keep the current loader.
  A Forebay plan needs those choices ahead of time.

## Why Forebay does not run a Dataset each epoch

A generic worker adapter would keep the decisions that matter for scheduling inside user code.
In the image comparison, three choices explain why Forebay takes a different route.

- **Expose the reads.** Index files once so the scheduler can see adjacent byte ranges and plan ahead.
  When each sample lives in a separate file, [changing the layout](../concepts/priming.md) can reduce
  the request count.
- **Choose where the batch becomes float32.** The image reference collates float32 tensors in shared
  memory and copies them into pinned memory. Forebay transfers 8-bit crops and forms the float batch
  on the GPU. At the fastest training settings the process trees used 8.3 GB and 2.2 GB of host memory
  respectively. Forebay used more [GPU memory](#memory).
- **Make draws reproducible across workers.** The reference reproduced pixels after replay with the same
  workers. A sample key also lets it reproduce them across worker counts. Forebay supplies a draw key
  for each sample use, including for [custom Python stages](../guides/migrate-pytorch.md#dataset-and-__getitem__).

Keep the parts of the existing loader you trust. [Convert deterministic samples once](../guides/custom-loaders.md#convert-an-existing-loader)
or index the original files in place. Run custom work in a `forebay.Python` source or `.map`, then
[replace one measured bottleneck at a time](../guides/migrate-pytorch.md#where-to-start-and-when-to-stop).
