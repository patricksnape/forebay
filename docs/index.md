---
hide:
  - navigation
---

# forebay { .fb-title }

<div class="fb-hero" markdown>

![forebay](assets/forebay-wordmark.png){ .fb-wordmark }

Forebay reads images, video, audio, text and tensors from local files or object storage.
A plan selects the samples for each training step. A pipeline decodes those samples, applies
transforms and delivers a batch in the array library you use.

[Install](getting-started/install.md){ .md-button .md-button--primary }
[First pipeline](getting-started/first-pipeline.md){ .md-button }
[Design](concepts/design.md){ .md-button }

</div>

The following example uses a dataset that already has a Forebay manifest. To create one for your
own files or an existing Lance dataset, see [Getting data in](guides/ingest.md).

```python
from itertools import islice

import forebay

ds = forebay.Dataset("s3://bucket/imagenet.lance")
plan = forebay.Plan(ds, batch=256, seed=0, shuffle=forebay.Blocks(64, 16))
pipe = forebay.Pipeline(plan).image(size=224).augment(forebay.Normalize()).to_torch("cuda:0")

# Estimate read requests for the first 500 steps from the manifest.
view = pipe.plan_view(steps=500)
print(view.sql("SELECT AVG(gets) AS requests_per_step FROM steps"))

# Measure batch delivery. In a training loop, pass each batch to the model here.
for step, batch in islice(pipe, 20):
    images = batch["image"]  # float32 tensor on cuda:0, shape (256, 3, 224, 224)

pipe.explain()
```

## Where training waits for data

When the GPU waits for a batch, the delay can come from reading the data, decoding it, or transferring
it to the device.

1. **Storage.** A dataset larger than the page cache needs fresh reads each epoch.
2. **Requests.** Reading one small file per sample can exhaust an object store's request budget while
   using only a fraction of its bandwidth.
3. **Decode and transfer.** The network, CPU decoders and host-to-device link each have a throughput
   limit. Measuring them separately shows which stage holds up the next batch.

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


## How Forebay uses the plan

For a given dataset and sampling configuration, the plan determines which samples each rank will read
at each step. Forebay uses those positions to schedule reads before the model needs the batch.

- **Block reads.** The byte ranges of the next steps are known, so neighbouring ranges merge into one
  request. Most training does not need every sample to be independently random in every run. Blocks of
  adjacent rows, mixed within a window, cost one request per block and still give well-mixed batches.
  `pipe.tradeoffs()` shows the trade-off before training, so it is not discovered afterwards.
- **Prefetch.** Forebay reads, decodes and transfers upcoming batches while the model runs.
  [`pipe.explain()`](concepts/explain.md) reports whether training still waited for data.
- **The sampling distribution, up front.** [`plan_view`](guides/plan-view.md) answers SQL questions about
  any future step from the manifest and media indexes, before decoding samples. It covers class balance, repeats, curriculum,
  and the requests and bytes of every step. `check()` finds plans that the data cannot satisfy before a
  training run finds them for you.
- **Reproducible sampling.** With the same plan, changing the number of ranks preserves the planned
  global row sequence. CPU and GPU decoders can produce slightly different pixels. Batch-level Mixup
  and Mosaic also depend on which samples share a rank. See [determinism and resume](help/faq.md#is-a-run-reproducible).

## Prime data for repeated runs

If a batch draws 64 images from 64 separate files, forebay can start those reads early, but it still has to
open each file. Priming writes a separate copy in which the images the pipeline reads together are grouped
into larger files. It can also resize the images once, so each epoch has fewer pixels to decode.

Start with the original data. If `pipe.explain()` shows that small reads or image decoding are holding up
training, consider priming before a long run. The [Priming guide](concepts/priming.md) shows how.

## Design goals

| goal | how |
|---|---|
| **Overlap loading with training** | Native threads prepare batches ahead of time. A CUDA event signals when a batch is ready for the training stream. |
| **Zero-copy wherever possible** | Bytes land in pinned memory once and move to the GPU by DMA. Batches are exported through DLPack without a copy, and host arrays are views of the lanes' memory. |
| **Sampling that permits block reads** | The shuffle modes (`Runs`, `Blocks` and window plans) trade per-sample randomness for fewer, larger reads. The cost of each choice is measured before training. |
| **Compressed for as long as possible** | JPEG, video and compressed tensors stay compressed across the network, host memory and PCIe. NVDEC, nvJPEG and GPU kernels decode them on the device. Video reads start at the keyframe needed to decode the requested frames. |
| **No Python multiprocessing** | There are no worker processes and no pickling. Decode, augmentation and batching run in Rust, CUDA and Triton, and Python runs only where you ask for it, in `.map` and `.python`. |
| **Fast augmentation you can extend** | The built-in augmentations are Triton kernels over whole batches, shipped precompiled. [`Pipeline.kernel`][forebay.Pipeline.kernel] runs your own Triton kernels as pipeline stages, scheduled like the built-ins and with no Python per sample ([Custom kernels](guides/kernels.md)). |

## How fast

The [loader zoo](examples/index.md) measures batch delivery on an A100-SXM4-80GB with 16 CPU cores
and 64 GiB of RAM. Each recipe describes which outputs it compared with its reference loader and
which pixel or audio differences it allowed. The rates below are samples per second.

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
- [Design](concepts/design.md) explains why forebay plans ahead, primes, reads compressed byte ranges and
  uses Lance.
- [Concepts](concepts/index.md) introduces Dataset, Plan and Pipeline, and how each shuffling choice costs
  IO.
- [Choosing settings](concepts/performance.md) shows how to find the bottleneck with `explain`, then tune
  and prime.
- [Guides](guides/index.md) are organised by modality and feature, and [Examples](examples/index.md) by
  workload.
- The [API reference](reference/index.md) documents every public name.
