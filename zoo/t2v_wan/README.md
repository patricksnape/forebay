# Text-to-video training input: Wan 2.1 / 2.2 on images and videos (musubi-tuner)

Canonical: musubi-tuner's Wan dataset rules (kohya-ss/musubi-tuner, `src/musubi_tuner/dataset/`: `bucket.py`
`BucketSelector`, `media_utils.py` `load_video` / `resize_image_to_bucket`, `image_video_dataset.py`
`VideoDataset(frame_extraction="head")`), imported from a clone by path (the repository has no root licence file:
nothing of it is copied here). Wan trains on images and videos together: every sample takes the bucket of a
fixed area (480p: 832 x 480) nearest its aspect ratio, every side a multiple of 16; a video gives a clip of
4k + 1 frames at 16 fps; an image is a one-frame clip. musubi caches each sample's VAE latent and T5 embedding
once and trains on the cache in per-(frames, height, width) batches.

forebay (`forebay_loader.py`): one plan over the dataset's manifest plans both paths, `forebay.Plan(units=
forebay.Clips(frames=(81, 49, 33, 17), fps=16), batching=forebay.Buckets(sizes=, batch=))`. A video row is one
clip of the longest of (81, 49, 33, 17) frames it holds at 16 fps (a shorter video is not used), an image row a
one-frame clip; each sample takes the nearest bucket, so its key is (frames, height, width), and a batch is one
key at that key's batch size (here musubi's per-dataset sizes: images 4, clips 1). Each step is all images or all
clips across ranks.
- Pixel path (`pixel_pipeline`, `forebay.Image("image")` and `forebay.Video("video")`): the image engine reads the image steps and the video engine the clip steps,
  each sample resized to cover its bucket and centre cropped on the GPU: `[B, frames, 3, H, W]` uint8.
- Cache step (`cache_latents`): one epoch of the pixel path in plan order, each sample's latent and text
  embedding written as a row (`forebay.writer`), with its key. The latent comes from
  `stand_in_vae`, a deterministic stand-in for Wan's VAE encoder (8 x 8 patch means of the first frame and of each
  run of four, `[16, F', H', W']` bf16: Wan's shape and strides), and the text embedding from `stand_in_text`
  (`[words, 4096]` bf16, seeded): the real encoders (Wan2.1_VAE, umT5-XXL) do not fit next to the loader on an
  8 GB GPU, and the entry checks the loader, not the models.
- Latent path (`latent_pipeline`, `forebay.Tensor("latent")` and `forebay.Tensor("t5", pad=512)`): the cached
  rows, planned by the same plan from their recorded key; the cache writes each latent at its shape
  (`writer.Tensor(shape=(16, None, None, None))` records the lengths of the axes that vary), and the tensor engine
  reads each step's latents at its key's shape, `[B, 16, F', H', W']` (three axes vary with the key, fixed within
  it), and the text embeddings `[B, 512, 4096]` with their lengths.

Data (`prepare.py OPENVID_TAR PD12M_DIR OUT_DIR [N_VIDEOS] [N_IMAGES]`): the first 120 clips of OpenVid-1M-wds
train shard 000000 (CC-BY-4.0; 1920x1080, 1280x720 and 512x512 sources, 24 to 30 fps) and 600 PD12M images (CC0;
JPEG only), indexed in place, then primed (`forebay.prime`): videos re-encoded as H.264 by `forebay.writer.Video`
(OpenVid holds MPEG-4 Part 2 clips, which NVDEC does not decode) with a keyframe every second, both media at a
short side of at most 480; then the cache step.

Check (`python zoo/t2v_wan/check.py OUT_DIR MUSUBI_REPO`; musubi-tuner f8a1b03):
| | result |
|---|---|
| bucket sizes = musubi's `BucketSelector((832, 480), "wan")` | 42 / 42 |
| each sample's bucket = musubi's (`Buckets(metric=forebay.BucketMetric.ASPECT)`) | 716 / 720; the other 4 are primed images whose source aspect sits between two buckets (gap below 0.0012; 1 exact square) |
| each video's tier = musubi's longest target frame count at 16 fps | 120 / 120 |
| epoch 0 (`Last.PARTIAL`): every sample once, each step one key at its batch size and shape | 720 samples, 35 keys, 282 steps |
| images vs `resize_image_to_bucket` (LANCZOS up / INTER_AREA down, then crop; forebay: GPU bilinear) | median 1.28, worst 6.60 levels mean abs |
| clip frames vs `load_video` at the bucket, frame for frame | median 1.35, worst 4.74 levels mean abs |
| latents: each step's rows one key by their own columns, `[B, 16, F', H', W']` of it, each slot's sum its row's | 282 / 282 steps |
| latents: every cached row once per epoch, keys as plain Python groups them; rank 1 of 2 from step 3 | ok |

Throughput (`bench.py OUT_DIR MUSUBI_REPO`; Ryzen 5 3600, RTX 2060 SUPER, 32 GB; images and clips each count as
one sample, 20 s runs after a warm-up, median of 3):
| | samples/s | RAM added / VRAM added | first batch |
|---|---|---|---|
| musubi-tuner decode + resize (8 workers, one sample per batch) | 16 | +1.7 / +0.0 GB | 0.23 s |
| forebay pixel path | 492 (x30) | +0.5 / +3.6 GB | 0.12 s |
| forebay latent path (cached rows, ~1 MB each) | 7,114 | +0.3 / +0.2 GB | 0.15 s |

musubi's number is the work of its cache step per sample (it decodes each video from frame 0 with PyAV, then
resizes each frame with PIL / OpenCV); its training then reads the per-item `.safetensors` caches, which this
entry does not write, so only forebay's latent read is measured.

Gaps:
- OPEN (small): a primed image's manifest keeps its source size, whose aspect its resize rounds; musubi sizes the
  stored file. Both take the nearest bucket in width / height (`Buckets(metric=forebay.BucketMetric.ASPECT)`).
- OPEN: musubi's `frame_extraction="head"` caches a clip of every tier a video holds (all from frame 0); the media
  plan takes one clip of the longest per video and epoch (the rule this entry follows), also from frame 0.
- OPEN: the latent path reads tensors alone; tensors beside a media plan's pixels (a cached text embedding with
  the pixel path) need a join of the tensor engine with the image and video engines taking turns.
- Data: PD12M lists a few GIFs as `.jpeg` files (1 in the first 600); forebay decodes no GIF, so `prepare.py`
  keeps JPEG files only. Priming such a row failed with "png: not a JPEG, PNG, ... image", naming neither the
  row nor the format it found.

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
