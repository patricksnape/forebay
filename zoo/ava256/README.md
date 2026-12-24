# Codec Avatars decoder input: AVA-256 SingleCaptureDataset

## Original loader

The official `SingleCaptureDataset` (facebookresearch/ava-256; reference.py builds it):
per (frame, camera) the camera image and the average texture (AVIF in per-camera zips, decoded
with pillow-avif), the registered mesh vertices (PLY), head pose and the camera's calibration in
head coordinates; a torch DataLoader with its `none_collate_fn` (samples it cannot load are
dropped).

## Forebay pipeline

Image engines over the zip members (AVIF: libdav1d + YUV -> RGB), the texture as a second
image column, vertices / pose / calibration as tensor columns; primed + tuned for the pipeline.

## Data

One capture (20230405--1635--AAN112, 8 cameras), fetched from the public bucket
(`urls.txt`); `prepare.py` indexes the zips in place (members are read by range, nothing
extracted). The published zips are complete; each camera simply lacks 0-7 of the 5,022 listed
frames (5,015-5,022 members per camera), as upstream: the official loader drops those samples,
Forebay's index lists only the frames present.

## Check

`python zoo/ava256/check.py CAPTURE_DECODER_DIR INDEX_DIR`: every (frame, camera) once per
epoch; camera image vs the official loader (mean < 0.2 levels); texture (max <= 5 levels); mesh
vertices, head pose, camera rotation / position and focal / principal point equal.

## Throughput

`python zoo/ava256/bench.py CAPTURE_DECODER_DIR INDEX_DIR BAKE_DIR` compares the loaders.
[Performance](../../docs/performance/index.md) has the results.

## Differences

- AVIF decodes on the CPU (libdav1d), not on NVDEC.
- Forebay converts YUV to RGB in float, libyuv in fixed point: within 1 level on all but ~0.01% of pixels (<= 4).

## Upstream
[facebookresearch/ava-256](https://github.com/facebookresearch/ava-256/tree/a9d2fbe85c2139d1c072212287b484309f3460e7) at commit `a9d2fbe85c2139d1c072212287b484309f3460e7` (commit of 2025-06-17, the current head; no releases).

- The "upstream default" row runs its dataset class, imported from a clone.
- Upstream's own machine settings: 4 workers, batches of 4, `prefetch_factor` 2 (torch's default). The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| dataset, `__getitem__` | [`data/ava_dataset.py`, line 337](https://github.com/facebookresearch/ava-256/blob/a9d2fbe85c2139d1c072212287b484309f3460e7/data/ava_dataset.py#L337-L338) |
| per-sample load, AVIF decode | [`data/ava_dataset.py`, line 259](https://github.com/facebookresearch/ava-256/blob/a9d2fbe85c2139d1c072212287b484309f3460e7/data/ava_dataset.py#L259-L335) |
| collate | [`data/ava_dataset.py`, line 48](https://github.com/facebookresearch/ava-256/blob/a9d2fbe85c2139d1c072212287b484309f3460e7/data/ava_dataset.py#L48-L52) |
| `DataLoader` | [`ddp-train.py`, line 136](https://github.com/facebookresearch/ava-256/blob/a9d2fbe85c2139d1c072212287b484309f3460e7/ddp-train.py#L136-L144) |
| batch size and workers | [`configs/config.yaml`, line 13](https://github.com/facebookresearch/ava-256/blob/a9d2fbe85c2139d1c072212287b484309f3460e7/configs/config.yaml#L13-L16) |

Where our loader differs from upstream's:

- batches of 16, pinned, shuffled by the `DataLoader` where upstream uses a `DistributedSampler`
- the samples are the capture's frames and cameras that exist; upstream drops the missing ones in its collate
