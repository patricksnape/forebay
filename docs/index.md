---
hide:
  - navigation
---

# forebay { .fb-title }

<div class="fb-hero" markdown>

![forebay](assets/forebay-wordmark.png){ .fb-wordmark }

**Keep the GPUs fed.** forebay loads training data for GPUs: images, video, audio, text and tensors, from
local disks or object stores, decoded and augmented on the GPU and handed to PyTorch, JAX or anything that
speaks DLPack. It plans every read before it happens, so the data path runs ahead of training instead of
behind it.

[Install](getting-started/install.md){ .md-button .md-button--primary }
[First pipeline](getting-started/first-pipeline.md){ .md-button }
[Design](concepts/design.md){ .md-button }

<div class="fb-install" markdown="0">
  <div class="fb-install-row"><span class="fb-install-label">Platform</span>
    <button data-key="os" data-value="linux">Linux</button><button data-key="os" data-value="windows">Windows</button><button data-key="os" data-value="macos">macOS</button></div>
  <div class="fb-install-row"><span class="fb-install-label">GPU driver</span>
    <button data-key="gpu" data-value="cu13">CUDA 13</button><button data-key="gpu" data-value="cu12">CUDA 12</button><button data-key="gpu" data-value="none">None</button></div>
  <div class="fb-install-cmd"><code></code><button class="fb-install-copy" type="button" title="Copy" aria-label="Copy the command"><svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path fill="currentColor" d="M19 21H8V7h11m0-2H8a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2m-3-4H4a2 2 0 0 0-2 2v14h2V3h12V1Z"/></svg></button></div>
</div>

</div>

```python
import forebay as fb

# The plan: every step's reads, from the seed. Blocks of 64 adjacent rows: one ranged read each.
plan = fb.Plan(fb.Dataset("s3://bucket/imagenet.lance"), batch=256, seed=0, shuffle=fb.Blocks(64, 16))

# The pipeline: decoded and augmented on the GPU, delivered on the device.
pipe = (fb.Pipeline(plan)
        .image(size=224)
        .augment(fb.RandomScaleCrop((224, 224)), fb.HFlip(0.5), fb.Normalize())
        .to_torch("cuda:0"))

# Before paying for a training run: what it will sample, and what it will cost to read.
view = pipe.plan_view(steps=500)
view.sql("SELECT label, COUNT(*) AS n FROM samples GROUP BY label")   # the sampling distribution
view.sql("SELECT AVG(gets) FROM steps")                               # object-store requests per step
pipe.explain()                                                        # the bottleneck on this machine

for step, batch in pipe:
    ...   # batch["image"]: float32 [256, 3, 224, 224], already on the GPU
```

## Data should never be the bottleneck

A GPU waiting for its next batch is compute you pay for and do not use. Three facts make that wait the
normal case rather than the exception:

1. **Datasets do not fit.** A training set is rarely resident in memory, or even on the training machine.
   It lives on network storage (S3, GCS, a shared filesystem), and every epoch reads it again.
2. **Remote storage is priced and limited by requests, not bytes.** An object store answers each request
   tens of milliseconds after it is made, caps the requests per second, and bills per request. Reading one
   small file per sample spends the budget on round trips: the bandwidth is there, the request rate is not.
3. **The path to the GPU has many stages, each with its own speed.** Storage, network, host memory, CPU
   decode and the PCIe link all have to keep up, with enough work in flight to cover each stage's latency.
   The goal at the end is to keep PCIe, the narrowest pipe into the GPU, busy with useful bytes.

<div class="fb-path" markdown="0" role="table" aria-label="The data path from storage to the GPU, with typical figures for each hop">
  <div class="fb-path-grid">
    <div class="fb-row-label fb-corner">Typical</div>
    <div class="fb-hop"><b>Object store</b><span>S3, GCS, HTTP</span></div>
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


## So plan ahead

The samples a training run reads, their order, crops and augmentations, all follow from a seed. Nothing
about them depends on what the model does. forebay makes that explicit: a
[`Plan`](concepts/model.md) is a pure function from (seed, step, rank) to that step's items, and
everything else follows from knowing the future.

- **Block reads.** The next steps' byte ranges are known, so neighbouring ranges merge into one request.
  Most training does not need every sample independently random in every run: blocks of adjacent rows,
  mixed within a window, cost one request per block and keep batches well mixed. The trade-off is shown
  before training (`pipe.tradeoffs()`), not discovered after.
- **Throughput allocated across the system.** Lookahead is sized from the measured latency of each stage,
  so reads, decode and transfers run far enough ahead to never stall the training stream, and no further.
- **The sampling distribution, up front.** [`plan_view`](guides/plan-view.md) answers questions about any
  future step with SQL, without reading data or touching a GPU: class balance, repeats, curriculum, the
  requests and bytes of every step. `check()` finds plans the data cannot satisfy before you spend a
  training run finding out.
- **Exact resume and reproducibility.** Resuming is asking for step `s`. The global batches are the same
  on 1 or 64 GPUs, and the same seed gives the same batches on any machine.

## Design goals

| goal | how |
|---|---|
| **Never block the training stream** | Native threads produce whole batches ahead of time; your CUDA stream waits on each batch's ready event, never on the host. |
| **Zero-copy wherever possible** | Bytes land in pinned memory once and move to the GPU by DMA; batches are exported through DLPack without a copy; host arrays view the lanes' memory. |
| **Sampling that permits block reads** | Shuffle modes (`Runs`, `Blocks`, window plans) trade per-sample randomness for fewer, larger reads, with the cost of each choice measured before training. |
| **Compressed for as long as possible** | JPEG, video and compressed tensors cross the network, host memory and PCIe compressed; NVDEC, nvJPEG and GPU kernels decode on the device. A 2-second clip of a 2-hour video costs a 2-second byte range. |
| **No Python multiprocessing** | No worker processes and no pickling: decode, augmentation and batching run in Rust and CUDA. Python runs only where you ask for it (`.map`, `.python`). |

## Find the bottleneck, then remove it

=== "Explain"

    ```python
    pipe.explain()   # what binds (reads, decode, PCIe, the GPU, your step) against this machine's limits,
                     # and the change that moves it, with its estimated gain
    ```

=== "Tune"

    ```python
    rep = fb.tune(pipe)              # sweeps threads, staging and lookahead on this machine
    pipe = pipe.tuned(rep.tuning)    # rep.tuning.save(path) keeps it for the next run
    ```

=== "Bake"

    ```python
    # Rewrite the dataset in the order this pipeline reads it, at the resolution and in the codec it decodes
    # fastest: a shuffled epoch becomes long sequential reads of a few large objects.
    rep = fb.bake_for(pipe, "s3://bucket/imagenet-baked")
    pipe = rep.pipeline
    ```

## How fast

Each row of the [loader zoo](examples/index.md) is a canonical loader from another framework, the forebay
pipeline that produces the same batches (checked for equivalence), and the throughput of both on one
machine (RTX 2060 SUPER, Ryzen 5 3600: 6 cores, 12 threads):

| workload | canonical loader | forebay, data as-is | forebay, baked + tuned |
|---|---|---|---|
| ImageNet classification (timm RandAugment + erasing + Mixup) | 1,358/s | 11,228/s (×8.3) | 17,772/s (×13.1) |
| CLIP pretraining (open_clip webdataset) | 889/s | 3,315/s (×3.7) | 11,392/s (×12.8) |
| YOLO detection (ultralytics Mosaic + perspective + HSV) | 416/s | 2,890/s (×6.9) | 4,179/s (×10.1) |
| Optical flow (RAFT, Sintel) | 58/s | 640/s (×11.1) | 1,110/s (×19.2) |
| Robot learning (LeRobot pusht, AV1 video) | 950/s | 29,092/s (×30.6) | 29,021/s |
| Face landmarks (WFLW + 98 heatmaps) | 309/s | 10,362/s (×34) | 13,962/s (×45) |

The full table and methodology: [Performance](performance/index.md).

## Where to start

- [Install](getting-started/install.md), then [your first pipeline](getting-started/first-pipeline.md).
- [Design](concepts/design.md): why it plans ahead, bakes, reads compressed byte ranges and uses Lance.
- [Concepts](concepts/index.md): Dataset, Plan and Pipeline, and how shuffling choices cost IO.
- [Guides](guides/index.md) by modality and feature; [Examples](examples/index.md) by workload.
- [API reference](reference/index.md).

!!! warning "Status"
    forebay is pre-release: the API may still change, and until the first release it is built from source.
