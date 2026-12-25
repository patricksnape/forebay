# Align speech and video for TalkVerse { #speech-to-video-training-input-talkverse }

A speech-to-video model learns to animate a face from its voice. Each training sample
needs a long clip, the matching piece of audio and an embedding of the caption, and the
sound must line up with the lips. This example prepares that input as TalkVerse does for a
model in the style of Wan2.2-S2V.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` imports the dataset class `VideoDatasetWithContextDynamicReso` from a clone
of the TalkVerse repository. For each item, it takes these steps.

1. Decode every frame of the 25 fps video to a PIL image.
2. Pick the size bucket whose aspect ratio is nearest the first frame's, from its 720p
   table.
3. Draw a start frame between 0 and `frames - 145 - 40`, and keep 145 frames. The first 73
   are motion context, and the other 72 are the frames to generate.
4. Resize each frame to cover the bucket, then crop the centre.
5. Decode the whole audio track, average the channels and resample to 16 kHz. Keep the
   92,160 samples that start at `start / 25` seconds.
6. Load the caption's text embedding, of shape `[L, 4096]`, from a `.pt` file.
7. Draw a reference frame from the clip's window.

## The Forebay pipeline

The original decodes the whole video and its whole audio track to use a few seconds of
each. Forebay plans the clip first and reads only that part.

```python
plan = forebay.Plan(
    forebay.Dataset(uri),
    global_batch_size=1,
    seed=0,
    units=forebay.Clips(frames=145, fps=25, within=spans),
    # idx: the bucket of each video
    batching=forebay.Buckets(sizes=shapes, of=idx),
)
```

**Where a clip can start.** `spans` names an annotation set with one span per video, which
gives the range of start times. A video that is too short for a clip has no span, so the
plan never draws it.

**Which shape it gets.** The loader works out each video's bucket and crop box from the
width and height in the manifest, without decoding anything.
[`forebay.Buckets`][forebay.Buckets] gives every batch a single shape. The
[`forebay.CropBox`][forebay.CropBox] region of each video has the aspect ratio of its bucket.

**What is read.** [`forebay.Video`][forebay.Video] decodes the frames of the clip.
[`forebay.ClipAudio`][forebay.ClipAudio] reads the audio from the clip's first frame
onwards. [`forebay.Tensor`][forebay.Tensor] without a `rate` reads the whole text
embedding of the video, and `batch["context_len"]` gives its length.

**The reference frame** is one of the frames already delivered. `reference_frames` picks
it on the GPU.

<details markdown="1">
<summary>The complete loader</summary>

```python
--8<-- "zoo/s2v_talkverse/forebay_loader.py"
```

</details>

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/s2v_talkverse/check.py DATASET_DIR TALKVERSE_REPO` calls TalkVerse's
`__getitem__` for each clip that Forebay delivers, with the random start set to Forebay's.
The data is a stand-in in TalkVerse's layout. It has 64 Kinetics-400 clips with audio, at
three aspect ratios, and synthetic embeddings.

| | result |
|---|---|
| clip starts in TalkVerse's range; short videos never drawn | 24 / 24 |
| bucket shape | 24 / 24 |
| pixels (PIL bilinear resize and crop, against the GPU's crop-box resize) | mean 1.30, worst clip 2.64 uint8 levels |
| reference frame | worst 2.52 uint8 levels |
| audio, 92,160 samples | equal below 6 kHz: median 0.07 %, worst 0.31 % |
| text embedding | 24 / 24 bit-identical |

A level is a difference of one in an 8-bit pixel value.

You can pass a directory as a third argument to run the same check on a copy prepared by
[`prime_for`][forebay.priming.prime_for]. It passes too. The pixels are then 1.58 levels
from TalkVerse's on average, which includes the rounding of the second encode. The audio
and the embeddings do not change.

## Throughput

The batch size is 1, as in TalkVerse's training. Everything is delivered on the GPU, and
the clip is converted to `float` in [0, 1] as TalkVerse does. Rates are clips per second
in steady state, each the median of alternating runs. The machine had an A100-SXM4-40GB,
16 CPU cores and 64 GiB of RAM (Modal), and the data was in the page cache.
[Performance](../performance/index.md) describes the method.

| loader | rate | vs original | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| TalkVerse dataset (3 workers) | 0.60/s |  | 22.8 GB | 2.9 GB | 6.86 s |
| Forebay (NVDEC) | 7.33/s | x12.1 | 0.3 GB | 8.0 GB | 0.38 s |
| Forebay (CPU) | 6.98/s | x11.6 | 0.2 GB | 4.9 GB | 0.57 s |
| Forebay primed (NVDEC) | 7.57/s | x12.5 | 0.3 GB | 6.9 GB | 0.38 s |
| Forebay primed (CPU) | 7.41/s | x12.3 | 0.2 GB | 5.0 GB | 0.57 s |

Decoding sets the pace, either in one NVDEC session or in the CPU decoders. The benchmark
keeps NVDEC to one session because that is what fits on an 8 GB GPU with these clips. On
the A100 the NVDEC path takes 8.0 GB of GPU memory.

**Why does priming change so little?** These videos are already 720p, and every bucket
needs all of their pixels. `prime_for` keeps their size and only encodes them again, with
a keyframe interval measured for these clips. If your videos are larger than the buckets,
priming stores them at the size of the buckets, and there is less to decode.

### Memory

Each TalkVerse worker holds a whole decoded video and a `float` clip, about 2.5 GB. More
workers do not fit in 32 GB of RAM.

On the 8 GB GPU, the benchmark sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
The `float` copy of each clip takes 1.5 GB. Without the setting, those copies fragment
PyTorch's allocator until the decoder cannot allocate memory.

A clip of 145 frames at 720p takes about 375 MiB on the GPU as `uint8`, and the loader
holds several. This is what the loader alone added on the 8 GB desktop GPU.

| Setting | GPU memory added |
|---|---:|
| default (hybrid decoding, 3 NVDEC sessions) | 6.9 GB |
| `forebay.tuning.Video(sessions=1)` | 3.6 GB |
| `decode=forebay.VideoDecode.CPU` | 2.7 GB |

The default fits on its own, but not next to a training step that holds the 1.5 GB `float`
copy of a clip, as the benchmark does. Use one session or CPU decoding there.

A decoder that cannot allocate its memory stops the pipeline and says why. A clip that
fails to decode is counted in `batch["failures"]`.

## Caveats

- **The audio differs near 8 kHz.** torchaudio's default resampler has 6 zero crossings
  and a cutoff of 0.99, and starts to roll off from about 6 kHz. Forebay's has 16 zero
  crossings and keeps the band up to 8 kHz.
- **Some AAC audio decodes differently everywhere.** With perceptual noise substitution,
  the decoder generates the noise in some frequency bands itself. In those bands,
  Forebay's result differs from FFmpeg's.

## Upstream
[snap-research/TalkVerse](https://github.com/snap-research/TalkVerse/tree/3607ff253f01fdbe73b56fcf6dba56612384ed89) at commit `3607ff253f01fdbe73b56fcf6dba56612384ed89` (commit of 2026-01-30, the current head; no releases).

- The "upstream default" row runs its dataset class, loaded from a clone.
- Upstream's own machine settings: 2 workers. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| dataset, `__getitem__` | [`wan/src/dataset_resolution_bins.py`, line 186](https://github.com/snap-research/TalkVerse/blob/3607ff253f01fdbe73b56fcf6dba56612384ed89/wan/src/dataset_resolution_bins.py#L186-L417) |
| resize and crop | [`wan/src/dataset_resolution_bins.py`, line 175](https://github.com/snap-research/TalkVerse/blob/3607ff253f01fdbe73b56fcf6dba56612384ed89/wan/src/dataset_resolution_bins.py#L175-L183) |
| `DataLoader` | [`train_s2v_5b.py`, line 919](https://github.com/snap-research/TalkVerse/blob/3607ff253f01fdbe73b56fcf6dba56612384ed89/train_s2v_5b.py#L919-L926) |
| workers | [`scripts/train_s2v_5b_ddp.sh`, line 187](https://github.com/snap-research/TalkVerse/blob/3607ff253f01fdbe73b56fcf6dba56612384ed89/scripts/train_s2v_5b_ddp.sh#L187) |

Where our loader differs from upstream's:

- no distributed sampler: one GPU
