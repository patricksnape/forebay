---
hide:
  - navigation
---

# forebay { .fb-title }

<div class="fb-hero" markdown>

![forebay](assets/forebay-wordmark.png){ .fb-wordmark }

Forebay is a Python library for loading training data. It plans which samples go into
each batch so it can read, decode and transform the next batch while your model trains.

[Install](getting-started/install.md){ .md-button .md-button--primary }
[Read your first batch](getting-started/first-pipeline.md){ .md-button }
[Design](concepts/design.md){ .md-button }

</div>

## Load images for training

Suppose you have a folder of ImageNet training images, organised by class. Here’s
how to load them into PyTorch on a GPU. If you’d like to try a smaller example on
the CPU, [read your first batch](getting-started/first-pipeline.md) with NumPy.

```python
--8<-- "snippets/home_imagenet.py"
```

```text
torch.Size([256, 3, 224, 224]) torch.Size([256])
```

The [dataset](concepts/manifest.md) records where to find each image and its label.
The [plan](concepts/model.md) chooses 256 images per step. The pipeline crops,
flips and normalises the images, then returns them with their labels on `cuda:0`.
For example, `labels[0]` is the class of `images[0]`.

You only need to index the images once. On subsequent runs, open the dataset with
`forebay.Dataset("data/imagenet-train")`. For other formats and files on S3, see
[Getting data in](guides/ingest.md).

## What can you learn from a plan? { #so-plan-ahead }

A seed determines the order of the samples and the random choices for each one.
You can use this to answer questions about a run before you start it.

- **Are the classes balanced?** [`plan.view()`](guides/plan-view.md) lets you count
  labels and repeated samples without decoding any images. Use `train.check()` to
  find sampling rules the dataset cannot satisfy.
- **What will the model see?** [`train.batch_at(42)`](guides/before-training.md)
  gives you the batch for step 42, including the random crops and flips.
  Use `train.positions_of(row)` to find a particular image and `train.item_at(position)`
  to inspect it.
- **Will the pipeline fit in memory?** [`train.resources()`](concepts/memory.md)
  compares the memory the pipeline needs with what’s available on the host and GPU.

The plan also lets you [resume training](concepts/model.md#exact-resume) at the
next step. Most plans preserve the global sample order even if you change the number
of GPUs. Audio batches sized by [`Budget`][forebay.Budget] require the same number
of data-parallel ranks. See [reproducibility](help/faq.md#is-a-run-reproducible) for details about
decoders and batch transforms such as Mixup.

## How data reaches the GPU { #data-should-never-be-the-bottleneck }

Reading an image from an object store can take longer than processing it.
If several images occupy adjacent parts of the same file, Forebay can combine
those reads into a single request. With GPU decoding, the images stay compressed
all the way to the GPU, so fewer bytes cross the PCIe link.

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

### Design goals

Forebay uses native threads to prepare batches ahead of time. You don’t need to
start Python worker processes or copy each batch into your training framework.
Built-in transforms operate on whole batches. You can also add
[custom kernels and Python functions](guides/kernels.md).

The [design guide](concepts/design.md) explains how the data layout, shuffle order
and choice of decoder affect the cost of reading a batch.

## When planning helps

A faster loader makes the biggest difference when the model spends time waiting
for data. Compare these two measurements of ResNet-18 training.

| Machine | PyTorch `DataLoader` | Forebay |
|---|---:|---:|
| [4 A100s, 32 cores](concepts/performance.md#measured-on-4-a100s) | 14,403 images/s | 39,154 images/s |
| [RTX 2060 SUPER, Ryzen 5 3600](guides/migrate-pytorch.md#worker-processes-against-forebay-measured) | 1,116 images/s | 1,252 images/s |

On the RTX 2060 SUPER, Forebay could supply augmented images 12 times as fast as
the `DataLoader`. Training sped up by only 12% because the GPU was already busy
for most of each step.

After a few hundred training steps, use [`train.explain()`](concepts/explain.md)
to see how long your model waited for data. `train.ceiling(train_step)` estimates
how fast the model could train if each batch were ready immediately.

## Prime data for repeated runs

If a batch draws 64 images from 64 separate files, Forebay can start those reads early, but it still has to
open each file. Priming writes a separate copy in which the images the pipeline reads together are grouped
into larger files. It can also resize the images once, so each epoch has fewer pixels to decode.

Start with the original data. If `train.explain()` shows that small reads or image decoding are holding up
training, consider priming before a long run. The [Priming guide](concepts/priming.md) shows how.

## How fast can Forebay load data? { #how-fast }

The [examples](examples/index.md) compare Forebay with the original data loader
for each workload. Each example explains how to check that the loaders agree.
The table shows samples per second on an A100-SXM4-80GB with 16 CPU cores and
64 GiB of RAM.

| Workload | Original loader | Forebay | Forebay after optimisation |
|---|---|---|---|
| ImageNet classification (timm RandAugment + erasing + Mixup) | 2,069/s | 15,102/s (×7.3) | 29,179/s (×14.1), primed and tuned |
| CLIP pretraining (open_clip webdataset) | 1,578/s | 7,419/s (×4.7) | 23,300/s (×14.8), primed and tuned |
| YOLO detection (ultralytics Mosaic + perspective + HSV) | 1,167/s | 2,363/s (×2.0) | 6,266/s (×5.4), primed and tuned |
| Optical flow (RAFT, Sintel) | 108/s | 1,200/s (×11.1) | 1,612/s (×14.9), primed and tuned |
| Robot learning (LeRobot pusht, AV1 video) | 828/s | 20,482/s (×24.7) | 24,356/s (×29.4), tuned |
| Face landmarks (WFLW + 98 heatmaps) | 988/s | 19,107/s (×19.3) | 20,933/s (×21.2), tuned |

See [Performance](performance/index.md) for the full results and benchmark method.

## Where to start

- [Getting started](getting-started/index.md) takes you from installation to a complete training loop.
- [Coming from PyTorch](guides/migrate-pytorch.md) shows how to replace an existing `DataLoader`.
  For language models, see [supervised fine-tuning](guides/language-models.md#supervised-fine-tuning)
  and the [TRL example](examples/sft_trl.md).
- [Guides](guides/index.md) are organised by task and [examples](examples/index.md) by workload.
- [Concepts](concepts/index.md) explains how Forebay works. [Choosing settings](concepts/performance.md)
  shows how to tune a pipeline for your machine.
- The [API reference](reference/index.md) describes each public class and function.
