# Text-to-video training on images and videos: Wan (musubi-tuner)

## What the canonical loader does
musubi-tuner (kohya-ss) trains Wan 2.1 and 2.2 on images and videos together. Its dataset code
(`src/musubi_tuner/dataset/`: `bucket.py`, `media_utils.py`, `image_video_dataset.py`) prepares each sample in
these steps:

1. It picks the bucket of a fixed area (480p: 832 x 480) whose aspect ratio is nearest the sample's, every side
   a multiple of 16 (`BucketSelector`).
2. A video gives a clip of 4k + 1 frames at 16 fps from its first frame (`frame_extraction="head"`), of each
   target frame count it holds; an image is a one-frame clip.
3. It resizes each frame to cover the bucket and crops the centre (`resize_image_to_bucket`).
4. A cache step encodes each sample's VAE latent and T5 text embedding once, and training reads the cache in
   batches of one `(frames, height, width)` key.

The entry imports these rules from a clone of musubi-tuner, in `reference.py`.

## The forebay pipeline
```python
--8<-- "zoo/t2v_wan/forebay_loader.py"
```

- One plan holds both media: `forebay.Clips(frames=(81, 49, 33, 17), fps=16)` gives each video one clip of the
  longest tier it holds (a shorter video is not used), and an image row is a one-frame clip.
  `forebay.Buckets(sizes=..., batch=...)` gives each sample the nearest bucket, so its key is `(frames, height,
  width)`, and each key its own batch size per rank. Each step is all images or all clips on every rank.
- `plan.steps(epoch)` and `plan.samples(epoch)` count an epoch exactly before anything is read; they vary from
  epoch to epoch, because each key's leftover samples carry into the next epoch (`Last.WRAP`).
- The pixel path reads the image steps with [`forebay.Image`][forebay.Image] and the clip steps with
  [`forebay.Video`][forebay.Video], each sample resized to cover its bucket and centre cropped on the GPU:
  `batch["video"]` is `[B, frames, 3, H, W]` uint8, an image step's frames 1.
- The latent path reads the cached rows with [`forebay.Tensor`][forebay.Tensor]: each step's latents at its key's
  shape, `[B, 16, F', H', W']`, and the text embeddings padded to 512 with their lengths.
- Every batch has `batch["weight"]`: one over the step's real samples, over every rank, and 0 for a filler slot
  (`Last.PARTIAL`).

## A training step
The loss weighs each sample by `batch["weight"]`, so a step of 8 images and a step of 1 clip count alike. This
runs on the toy data it makes, on a GPU or the CPU:

```python
--8<-- "docs/snippets/trainer_wan.py"
```

## Checked against the canonical loader
`python zoo/t2v_wan/check.py OUT_DIR MUSUBI_REPO` (musubi-tuner f8a1b03) runs on 120 OpenVid-1M clips and 600
PD12M images, primed with `forebay.prime` (videos re-encoded as H.264, both media at a short side of at most 480):

| | result |
|---|---|
| bucket sizes = musubi's `BucketSelector((832, 480), "wan")` | 42 / 42 |
| each sample's bucket = musubi's | 714 / 720; the other 6 sit between two buckets |
| each video's tier = musubi's longest target frame count at 16 fps | 120 / 120 |
| epoch 0: every sample once, each step one key at its batch size and shape | 720 samples, 35 keys, 282 steps |
| images against `resize_image_to_bucket` (forebay: GPU bilinear) | median 1.28, worst 6.60 uint8 levels |
| clip frames against `load_video` at the bucket | median 1.33, worst 3.71 uint8 levels |
| latents: each step one key, `[B, 16, F', H', W']`, each slot its row's | 282 / 282 steps |

The six samples between two buckets differ because musubi takes the nearest width over height and the default
metric the nearest log aspect ratio; `forebay.Buckets(metric=forebay.BucketMetric.ASPECT)` takes musubi's.

## Throughput
On a Ryzen 5 3600 with an RTX 2060 SUPER and 32 GB (`bench.py OUT_DIR MUSUBI_REPO`; images and clips each count as
one sample, 20 s runs after a warm-up, median of 3):

| | samples/s | RAM added / VRAM added | first batch |
|---|---|---|---|
| musubi-tuner decode and resize (8 workers, one sample per batch) | 16 | +1.7 / +0.0 GB | 0.23 s |
| forebay pixel path | 492 (x30) | +0.5 / +3.6 GB | 0.12 s |
| forebay latent path (cached rows, ~1 MB each) | 7,114 | +0.3 / +0.2 GB | 0.15 s |

musubi's number is the work of its cache step per sample; its training reads per-item `.safetensors` caches,
which this entry does not write.

## Caveats
- The entry's latent and text encoders are deterministic stand-ins with Wan's shapes and strides: the real
  encoders do not fit next to the loader on an 8 GB GPU, and the entry checks the loader.
- musubi caches a clip of every tier a video holds; the plan takes one clip of the longest per video and epoch.
- The latent path reads tensors alone; a cached text embedding beside the pixel path is not offered.

## Upstream
[kohya-ss/musubi-tuner](https://github.com/kohya-ss/musubi-tuner/tree/f8a1b03794a49239a3539015075f5123d6c07d66) at commit `f8a1b03794a49239a3539015075f5123d6c07d66` (v0.3.6).

- The "upstream default" row runs its decode, resize and bucket functions, imported from a clone.
- Upstream's own machine settings: as many threads as CPUs less one, in one process. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| video decode | [`src/musubi_tuner/dataset/media_utils.py`, line 282](https://github.com/kohya-ss/musubi-tuner/blob/f8a1b03794a49239a3539015075f5123d6c07d66/src/musubi_tuner/dataset/media_utils.py#L282-L415) |
| resize to the bucket | [`src/musubi_tuner/dataset/media_utils.py`, line 104](https://github.com/kohya-ss/musubi-tuner/blob/f8a1b03794a49239a3539015075f5123d6c07d66/src/musubi_tuner/dataset/media_utils.py#L104-L140) |
| buckets | [`src/musubi_tuner/dataset/bucket.py`, line 41](https://github.com/kohya-ss/musubi-tuner/blob/f8a1b03794a49239a3539015075f5123d6c07d66/src/musubi_tuner/dataset/bucket.py#L41-L112) |
| the cache step's loader threads | [`src/musubi_tuner/dataset/image_video_dataset.py`, line 445](https://github.com/kohya-ss/musubi-tuner/blob/f8a1b03794a49239a3539015075f5123d6c07d66/src/musubi_tuner/dataset/image_video_dataset.py#L445-L598) |
| workers | [`src/musubi_tuner/cache_latents.py`, line 300](https://github.com/kohya-ss/musubi-tuner/blob/f8a1b03794a49239a3539015075f5123d6c07d66/src/musubi_tuner/cache_latents.py#L300) |

Where our loader differs from upstream's:

- torch `DataLoader` workers call the functions, where musubi's cache step calls them from threads
- batches of one: musubi forms its batches from the cache that this step writes
