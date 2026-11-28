# forebay

**Fast, framework-agnostic data loading for GPU training**: images, video, audio, text and tensors,
from local disks or object stores, decoded and augmented on the GPU and handed to PyTorch, JAX or
anything that speaks DLPack.

A *forebay* is the reservoir just upstream of a hydro plant's intake pipes, kept full so the turbines
never starve. That is the job: keep the GPUs fed.

```python
import forebay as fb

plan = fb.Plan(fb.Dataset("s3://bucket/imagenet"), batch=256, seed=0)
pipe = (fb.Pipeline(plan)
        .image(size=224)
        .augment(fb.RandAugment(m=9), fb.Normalize(MEAN, STD))
        .to_torch("cuda:0"))

for step, batch in pipe:        # batch["image"]: float32 [256, 3, 224, 224] on the GPU
    ...
```

## What is different

- **It plans ahead.** The order of every sample in every step is a pure function of the seed. forebay
  knows what step 5,000 reads long before it gets there, fetches it early, and resumes exactly
  (`pipe.state_dict()` is four integers). The global batches do not depend on the number of GPUs.
- **It reads only what it needs.** Byte-range reads from object storage, coalesced by a read
  scheduler; a 2-second clip of a 2-hour video costs a 2-second byte range.
- **It decodes and augments on the GPU, without Python per sample.** JPEG (nvJPEG and the hardware
  JPEG engine), NVDEC video, CPU fallbacks; crops, augmentations, Mixup, Mosaic and your own Triton
  kernels run fused on whole batches. There are no worker processes and no pickling: native threads
  produce finished batches, and your CUDA stream waits on each batch's ready event.
- **It tells you where the time goes.** `pipe.explain()` names the bottleneck against the machine's
  measured limits; `fb.tune` sweeps the runtime knobs; `fb.bake_for` rewrites a dataset in exactly
  the order and resolution a pipeline reads it.
- **No framework required.** NumPy is the only mandatory dependency. `.to_torch()`, `.to_jax()`,
  `.to_dlpack()` (any DLPack consumer, or raw device pointers), `.to_numpy()`.

## How fast

Each row of the [loader zoo](examples/index.md) is a canonical loader from another framework, the
forebay pipeline that produces the same batches (checked for equivalence), and the throughput of both
on one machine (RTX 2060 SUPER, Ryzen 5 3600: 6 cores, 12 threads):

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
    forebay is pre-release: the API may still change, and it is built from source (no wheels yet).
