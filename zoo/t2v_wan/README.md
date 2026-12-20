# Text-to-video training input: Wan 2.1 / 2.2 on images and videos (musubi-tuner)

Canonical: musubi-tuner's Wan dataset rules (kohya-ss/musubi-tuner, `src/musubi_tuner/dataset/`: `bucket.py`
`BucketSelector`, `media_utils.py` `load_video` / `resize_image_to_bucket`, `image_video_dataset.py`
`VideoDataset(frame_extraction="head")`), imported from a clone by path (the repository has no root licence file:
nothing of it is copied here). Wan trains on images and videos together: every sample takes the bucket of a
fixed area (480p: 832 x 480) nearest its aspect ratio, every side a multiple of 16; a video gives a clip of
4k + 1 frames at 16 fps; an image is a one-frame clip. musubi caches each sample's VAE latent and T5 embedding
once and trains on the cache in per-(frames, height, width) batches.

forebay (`forebay_loader.py`): one media plan over the dataset's manifest plans both paths. A video row is one
clip of the longest of (81, 49, 33, 17) frames it holds at 16 fps (a shorter video is not used), an image row a
one-frame clip; each sample takes the nearest bucket, so its key is (frames, height, width), and a batch is one
key at that key's batch size (here musubi's per-dataset sizes: images 4, clips 1). Each step is all images or all
clips across ranks.
- Pixel path (`pixel_pipeline`): the image engine reads the image steps and the video engine the clip steps,
  each sample resized to cover its bucket and centre cropped on the GPU: `[B, frames, 3, H, W]` uint8.
- Cache step (`cache_latents`): one epoch of the pixel path in plan order, each sample's latent and text
  embedding written as a row (`forebay.writer`), with its key and latent lengths. The latent comes from
  `stand_in_vae`, a deterministic stand-in for Wan's VAE encoder (8 x 8 patch means of the first frame and of each
  run of four, `[16, F', H', W']` bf16: Wan's shape and strides), and the text embedding from `stand_in_text`
  (`[words, 4096]` bf16, seeded): the real encoders (Wan2.1_VAE, umT5-XXL) do not fit next to the loader on an
  8 GB GPU, and the entry checks the loader, not the models.
- Latent path (`latent_pipeline`): the cached rows, planned by the same media plan from their recorded key; the
  tensor engine reads each step's latents at its key's shape, `[B, 16, F', H', W']` (three axes vary with the
  key, fixed within it), and the text embeddings `[B, 512, 4096]` with their lengths.

Data (`prepare.py OPENVID_TAR PD12M_DIR OUT_DIR [N_VIDEOS] [N_IMAGES]`): the first 120 clips of OpenVid-1M-wds
train shard 000000 (CC-BY-4.0; 1920x1080, 1280x720 and 512x512 sources, 24 to 30 fps) and 600 PD12M images (CC0;
JPEG only), indexed in place, then primed (`forebay.prime`): videos re-encoded as H.264 by `forebay.writer.Video`
(OpenVid holds MPEG-4 Part 2 clips, which NVDEC does not decode) with a keyframe every second, both media at a
short side of at most 480; then the cache step.

Check (`python zoo/t2v_wan/check.py OUT_DIR MUSUBI_REPO`; musubi-tuner f8a1b03):
| | result |
|---|---|
| bucket sizes = musubi's `BucketSelector((832, 480), "wan")` | 42 / 42 |
| each sample's bucket = musubi's | 714 / 720; the other 6 sit between two buckets (gap in log aspect below 0.001; 1 exact square) |
| each video's tier = musubi's longest target frame count at 16 fps | 120 / 120 |
| epoch 0 (`Last.PARTIAL`): every sample once, each step one key at its batch size and shape | 720 samples, 35 keys, 282 steps |
| images vs `resize_image_to_bucket` (LANCZOS up / INTER_AREA down, then crop; forebay: GPU bilinear) | median 1.28, worst 6.60 levels mean abs |
| clip frames vs `load_video` at the bucket, frame for frame | median 1.33, worst 3.71 levels mean abs |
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
- OPEN (API switch): the media plan and the tensor spec whose shape varies with the key are private
  (`forebay._media.MediaPlan`, `Buckets`, `Tensor`, `pipeline`; `forebay._units.Clips(frames=tiers, fps=)`). The
  switch makes them `forebay.Plan(units=forebay.Clips(frames=...), batching=forebay.Buckets(sizes=, batch=))` with
  `forebay.Video` / `forebay.Image` and `forebay.Tensor` sources, and this entry's loader follows.
- OPEN: a sample between two buckets: musubi takes the nearest in linear width / height, forebay in log aspect
  (and, for a primed image, the source's aspect, which the resize rounds): 6 of 720 here. `Buckets(metric=)` at
  the switch would make them agree.
- OPEN: the written latent is stored flat (`writer.Tensor(shape=(None,))`) with its lengths in three columns: a
  `Kind` shape may vary only on its first axis. The switch records a varying shape and its lengths when the
  writer writes it.
- OPEN: musubi's `frame_extraction="head"` caches a clip of every tier a video holds (all from frame 0); the media
  plan takes one clip of the longest per video and epoch (the rule this entry follows), also from frame 0.
- OPEN: the latent path reads tensors alone; tensors beside a media plan's pixels (a cached text embedding with
  the pixel path) need a join of the tensor engine with the image and video engines taking turns.
- Data: PD12M lists a few GIFs as `.jpeg` files (1 in the first 600); forebay decodes no GIF, so `prepare.py`
  keeps JPEG files only. Priming such a row failed with "png: not a JPEG, PNG, ... image", naming neither the
  row nor the format it found.
