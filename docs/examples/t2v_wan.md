# Train Wan on images and videos { #text-to-video-training-on-images-and-videos-wan-musubi-tuner }

Text-to-video models such as Wan 2.1 and 2.2 train on images and videos together. An image
is a clip of one frame, and videos come in many lengths and shapes. Only samples of the
same size can share a batch. This example plans both kinds with the rules of musubi-tuner,
by kohya-ss, and reads either the pixels or cached latents.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` imports the rules from a clone of musubi-tuner. They are in
`src/musubi_tuner/dataset/`, in `bucket.py`, `media_utils.py` and
`image_video_dataset.py`.

1. **Choose a size.** `BucketSelector` holds sizes of one area, 832 x 480 for 480p, whose
   sides are multiples of 16. Each sample takes the one with the nearest aspect ratio.
2. **Choose a length.** A video gives a clip of 4k + 1 frames at 16 fps, starting at its
   first frame (`frame_extraction="head"`). It gives one for each target length it can
   fill. An image is a clip of one frame.
3. **Resize.** `resize_image_to_bucket` makes each frame cover its bucket and crops the
   centre.
4. **Cache.** A separate step encodes the VAE latent and the T5 text embedding of each
   sample once. Training reads this cache, in batches that share one
   `(frames, height, width)` key.

## The Forebay pipeline

One plan holds the images and the videos.

```python
plan = forebay.Plan(
    forebay.Dataset(dataset_dir),
    global_batch_size=8,
    seed=0,
    units=forebay.Clips(frames=(81, 49, 33, 17), fps=16, column="video"),
    batching=forebay.Buckets(
        sizes=sizes, batch=batch_table, metric=forebay.BucketMetric.ASPECT
    ),
)
```

[`forebay.Clips`][forebay.Clips] with several frame counts gives each video one clip, of
the longest count it can fill. A video too short for 17 frames at 16 fps is not used. An
image row is a clip of one frame.

[`forebay.Buckets`][forebay.Buckets] gives each sample the nearest size.
`BucketMetric.ASPECT` measures the distance as musubi does. The sample's key is then
`(frames, height, width)`, and `batch=` sets how many samples of each key each rank gets
in a step. A step is all images or all clips, on every rank.

`plan.steps(epoch)` and `plan.samples(epoch)` count an epoch exactly before anything is
read. The counts vary between epochs. By default (`Last.WRAP`), the samples left over for
each key move into the next epoch.

### Pixels or latents

| Function | What it reads | What it delivers |
|---|---|---|
| `pixel_pipeline` | Images with [`forebay.Image`][forebay.Image] and clips with [`forebay.Video`][forebay.Video]. Each sample is resized to cover its bucket and cropped at the centre, on the GPU. | `batch["video"]`, `[B, frames, 3, H, W]` as `uint8`. An image has 1 frame. |
| `latent_pipeline` | The cached rows, with [`forebay.Tensor`][forebay.Tensor]. | The latents in the shape of the step's key, `[B, 16, F', H', W']`, and the text embeddings padded to 512 with their lengths. |

Every batch also has `batch["weight"]`. For a real sample it is one over the number of
real samples in the step, over every rank. With `Last.PARTIAL`, some slots at the end of
an epoch are filler, and their weight is 0.

<details markdown="1">
<summary>The complete loader</summary>

```python
--8<-- "zoo/t2v_wan/forebay_loader.py"
```

</details>

## A training step

A step may hold 8 images or 1 clip. Multiply the loss of each sample by `batch["weight"]`
and sum, so that both kinds of step count alike. This script makes its own toy data and
runs on a GPU or the CPU.

```python
--8<-- "docs/snippets/trainer_wan.py"
```

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/t2v_wan/check.py OUT_DIR MUSUBI_REPO` runs the check, here against
musubi-tuner f8a1b03. The data is 120 clips of OpenVid-1M and 600 images of PD12M.
`forebay.prime` prepared both with a short side of at most 480, and encoded the videos
again as H.264.

| | result |
|---|---|
| bucket sizes = musubi's `BucketSelector((832, 480), "wan")` | 42 / 42 |
| each sample's bucket = musubi's | 716 / 720; the other 4 sit between two buckets |
| each video's tier = musubi's longest target frame count at 16 fps | 120 / 120 |
| epoch 0: every sample once, each step one key at its batch size and shape | 720 samples, 35 keys, 282 steps |
| images against `resize_image_to_bucket` (forebay: GPU bilinear) | median 1.28, worst 6.60 uint8 levels |
| clip frames against `load_video` at the bucket | median 1.35, worst 4.74 uint8 levels |
| latents: each step one key, `[B, 16, F', H', W']`, each slot its row's | 282 / 282 steps |

Four images get another bucket because they sit almost exactly between two. The manifest
of a primed dataset keeps the size of the source image. Resizing rounds the aspect ratio
slightly, and musubi measures the stored file.

## Throughput

The machine had a Ryzen 5 3600, an RTX 2060 SUPER and 32 GB of RAM.
`bench.py OUT_DIR MUSUBI_REPO` counts an image or a clip as one sample. Rates are the
median of three runs of 20 s after a warm-up.

| | samples/s | RAM added / VRAM added | first batch |
|---|---|---|---|
| musubi-tuner decode and resize (8 workers, one sample per batch) | 16 | +1.7 / +0.0 GB | 0.23 s |
| Forebay pixel path | 492 (x30) | +0.5 / +3.6 GB | 0.12 s |
| Forebay latent path (cached rows, ~1 MB each) | 7,114 | +0.3 / +0.2 GB | 0.15 s |

The rate for musubi-tuner is for its caching step. In training it reads a `.safetensors`
file per sample, which this example does not write.

## Caveats

- **The encoders are stand-ins.** The latents and text embeddings have Wan's shapes and
  strides, but a simple fixed function makes them. The real encoders do not fit beside the
  loader on an 8 GB GPU, and this example checks the loader.
- **One clip per video.** musubi caches a clip of every length a video can fill. The plan
  takes the longest one, once per epoch.
- **Latents come alone.** The latent path reads only tensors. You cannot read a cached
  text embedding beside the pixel path.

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
