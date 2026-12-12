---
hide:
  - navigation
---

# forebay { .fb-title }

<div class="fb-hero" markdown>

![forebay](assets/forebay-wordmark.png){ .fb-wordmark }

Forebay is a framework agnostic data loading library that plans every read before training reaches it. Planning upfront fixes your sample distribution, and it lets forebay merge reads, decode ahead of the model and optimize your dataset for throughput.

[Install](getting-started/install.md){ .md-button .md-button--primary }
[First pipeline](getting-started/first-pipeline.md){ .md-button }
[Design](concepts/design.md){ .md-button }

</div>

Let's take a look at an example that sets up a classic ImageNet training mirroring torchvision's ImageNet recipe:

```python
--8<-- "snippets/home_imagenet.py"
```

After a few hundred steps of real training, [`train.explain()`](concepts/explain.md) says whether training
waited for data and what to change. To read other formats, or a dataset on S3, see
[Getting data in](guides/ingest.md).

## Data should never be the bottleneck

A GPU waiting for its next batch is compute you pay for and do not use. Three facts make that wait the
normal case rather than the exception.

1. **Datasets do not fit.** A training set is rarely resident in memory, or even on the training machine.
   It lives on network storage (S3 or a shared filesystem), and every epoch reads it again.
2. **Remote storage is priced and limited by requests, not bytes.** An object store answers each request
   tens of milliseconds after it is made, caps the requests per second, and bills per request. Reading one
   small file per sample spends that budget on round trips. The bandwidth is there, but the request rate
   is not.
3. **The path to the GPU has many stages, each with its own speed.** Storage, network, host memory, CPU
   decode and the PCIe link all have to keep up, and each needs enough work in flight to cover its
   latency. The aim is to keep PCIe, the narrowest pipe into the GPU, busy with useful bytes.

<div class="fb-path" markdown="0" role="table" aria-label="The data path from storage to the GPU, with typical figures for each hop">
  <div class="fb-path-grid">
    <div class="fb-row-label fb-corner">Typical</div>
    <div class="fb-hop"><b>Object store</b><span>S3, HTTP</span></div>
    <div class="fb-hop"><b>Network or NVMe</b><span>to the host</span></div>
    <div class="fb-hop"><b>Host memory</b><span>pinned staging</span></div>
    <div class="fb-hop"><b>PCIe</b><span>host to GPU</span></div>
    <div class="fb-hop fb-last"><b>GPU</b><span>decode, augment</span></div>
    <div class="fb-row-label">Latency</div>
    <div><b>20–100 ms</b><small>to first byte</small></div><div><b>0.1–1 ms</b><small>per request</small></div><div><b>~0.1 µs</b><small>per access</small></div><div><b>~10 µs</b><small>per copy</small></div><div><b>~5 µs</b><small>per kernel</small></div>
    <div class="fb-row-label">Throughput</div>
    <div><b>50–100 MB/s</b><small>per stream</small></div><div><b>1–12 GB/s</b><small>NIC or NVMe</small></div><div><b>~3 GB/s</b><small>per core</small></div><div><b>12 / 25 / 50 GB/s</b><small>PCIe 3 / 4 / 5</small></div><div><b>0.4–3 TB/s</b><small>GPU memory</small></div>
    <div class="fb-row-label">Limited by</div>
    <div><b>~5,500 req/s</b><small>per prefix, billed</small></div><div><b>the link</b><small>shared by the host</small></div><div><b>CPU cores</b><small>copies, CPU decode</small></div><div><b>one link</b><small>per GPU</small></div><div><b>decode engines</b><small>NVDEC, nvJPEG</small></div>
    <div class="fb-row-label">Data</div>
    <div class="fb-band fb-compressed"><b>compressed</b><small>every hop before the GPU</small></div>
    <div class="fb-band fb-decoded"><b>decoded</b><small>4–300× larger</small></div>
  </div>
</div>


## When planning helps

Planning removes waiting for data when reading or decoding is what holds training back: many small reads
against an object store, a request rate the store caps, decode that saturates the CPU cores, or batches that
cross PCIe larger than they need to. It cannot speed up a step that the GPU limits. On a Modal machine with 4
A100-SXM4-40GB GPUs and 32 cores, training
ResNet-18, forebay delivered 39,154 images/s against the torch DataLoader's 14,403, and priming the data added
nothing more, because the GPUs and DDP's gradient exchange set the pace
([measured on 4 A100s](concepts/performance.md#measured-on-4-a100s)). [`pipe.explain()`](concepts/explain.md)
says which case a run is in, and `pipe.ceiling(train_step)` how fast its step could go with free data. On one
Ryzen 5 3600 with an RTX 2060 SUPER, forebay delivered timm's ImageNet augmentation 12 times faster than a torch
`DataLoader` at its best worker count, but trained ResNet-18 only 13% faster, because the GPU set the pace
([measured in the migration guide](guides/migrate-pytorch.md#worker-processes-against-forebay-measured)).

## So plan ahead

The samples a training run reads, their order, their crops and their augmentations all follow from a
seed. None of them depends on what the model does. forebay makes this explicit. A
[`Plan`](concepts/model.md) is a pure function from (seed, step, rank) to that step's items, and the rest
of the design follows from knowing the future.

- **Block reads.** The byte ranges of the next steps are known, so neighbouring ranges merge into one
  request. Most training does not need every sample to be independently random in every run. Blocks of
  adjacent rows, mixed within a window, cost one request per block and still give well-mixed batches.
  `pipe.tradeoffs()` shows the trade-off before training, so it is not discovered afterwards.
- **Work ahead of the model.** Reads, decode and transfers for the next batches run while the model trains
  on this one. [`pipe.explain()`](concepts/explain.md) reports whether training still waited for data, and
  [`forebay.tune`](concepts/tuning.md) sizes how far ahead to run for your machine.
- **The sampling distribution, up front.** [`plan_view`](guides/plan-view.md) answers SQL questions about
  any future step from the manifest and media indexes, without decoding a sample or touching a GPU. It
  covers class balance, repeats, curriculum, and the requests and bytes of every step. `check()` finds plans that the data cannot satisfy before a
  training run finds them for you.
- **Any sample, before training reaches it.** `positions_of(row)` says where a row is delivered, and
  `item_at(position)` shows that sample exactly as training will see it, crop and augmentation included, even in
  the last epoch. `batch_at(step)` rebuilds the batch a log names, on any machine
  ([Before you train](guides/before-training.md)).
- **The memory, before the job starts.** `resources()` lists what every lane will hold in host, pinned and GPU
  memory against what the machine has free, and which setting shrinks each part.
- **Exact resume and reproducibility.** To resume, ask for step `s`. The plan's global row sequence is the
  same on 1 or 64 GPUs, so a checkpoint resumes on another number of GPUs, except under an audio
  [`Budget`][forebay.Budget], whose batches depend on the world size
  ([resuming](guides/migrate-pytorch.md#resume)). The same seed gives the same rows on
  any machine. Pixels can differ slightly
  between CPU and GPU decoders, and batch-level Mixup and Mosaic depend on which samples share a GPU
  ([determinism and resume](help/faq.md#is-a-run-reproducible)).

## Prime data for repeated runs

If a batch draws 64 images from 64 separate files, forebay can start those reads early, but it still has to
open each file. Priming writes a separate copy in which the images the pipeline reads together are grouped
into larger files. It can also resize the images once, so each epoch has fewer pixels to decode.

Start with the original data. If `pipe.explain()` shows that small reads or image decoding are holding up
training, consider priming before a long run. The [Priming guide](concepts/priming.md) shows how.

## Design goals

| goal | how |
|---|---|
| **Never block the training stream** | Native threads produce whole batches ahead of time. Your CUDA stream waits on each batch's ready event, never on the host. |
| **Zero-copy wherever possible** | Bytes land in pinned memory once and move to the GPU by DMA. Batches are exported through DLPack without a copy, and host arrays are views of the lanes' memory. |
| **Sampling that permits block reads** | The shuffle modes (`Runs`, `Blocks` and window plans) trade per-sample randomness for fewer, larger reads. The cost of each choice is measured before training. |
| **Compressed for as long as possible** | JPEG, video and compressed tensors stay compressed across the network, host memory and PCIe. NVDEC, nvJPEG and GPU kernels decode them on the device. A 2-second clip of a 2-hour video costs a byte range from the keyframe before it to its last frame. |
| **No Python multiprocessing** | There are no worker processes and no pickling. Decode, augmentation and batching run in Rust, CUDA and Triton, and Python runs only where you ask for it, in `.map` and `.python`. |
| **Fast augmentation you can extend** | The built-in augmentations are Triton kernels over whole batches, shipped precompiled. [`Pipeline.kernel`][forebay.Pipeline.kernel] runs your own Triton kernels as pipeline stages, scheduled like the built-ins and with no Python per sample ([Custom kernels](guides/kernels.md)). |

## How fast

Each row of the [loader zoo](examples/index.md) pairs a canonical loader from another framework with a
forebay pipeline that is checked against it: each recipe says which outputs it compares and which pixel or
audio differences it allows. Both were measured on one machine: an A100-SXM4-80GB with 16 CPU cores and
64 GiB of RAM.

| workload | canonical loader | forebay, data as-is | forebay, after optimization |
|---|---|---|---|
| ImageNet classification (timm RandAugment + erasing + Mixup) | 2,069/s | 15,102/s (×7.3) | 29,179/s (×14.1), primed and tuned |
| CLIP pretraining (open_clip webdataset) | 1,578/s | 7,419/s (×4.7) | 23,300/s (×14.8), primed and tuned |
| YOLO detection (ultralytics Mosaic + perspective + HSV) | 1,167/s | 2,363/s (×2.0) | 6,266/s (×5.4), primed and tuned |
| Optical flow (RAFT, Sintel) | 108/s | 1,200/s (×11.1) | 1,612/s (×14.9), primed and tuned |
| Robot learning (LeRobot pusht, AV1 video) | 828/s | 20,482/s (×24.7) | 24,356/s (×29.4), tuned |
| Face landmarks (WFLW + 98 heatmaps) | 988/s | 19,107/s (×19.3) | 20,933/s (×21.2), tuned |

[Performance](performance/index.md) has the full table and the methodology.

## Where to start

- [Install](getting-started/install.md), then [your first pipeline](getting-started/first-pipeline.md).
- Coming from a torch `DataLoader`? [The migration guide](guides/migrate-pytorch.md) gives a first step and a
  stopping point for each kind of existing loader, and measures both loaders on the same training jobs. Fine-tuning
  a language model goes straight to [Supervised fine-tuning](guides/language-models.md#supervised-fine-tuning) and
  the [TRL comparison](examples/sft_trl.md).
- [Design](concepts/design.md) explains why forebay plans ahead, primes, reads compressed byte ranges and
  uses Lance.
- [Concepts](concepts/index.md) introduces Dataset, Plan and Pipeline, and how each shuffling choice costs
  IO.
- [Choosing settings](concepts/performance.md) shows how to find the bottleneck with `explain`, then tune
  and prime.
- [Guides](guides/index.md) are organised by modality and feature, and [Examples](examples/index.md) by
  workload.
- The [API reference](reference/index.md) documents every public name.
