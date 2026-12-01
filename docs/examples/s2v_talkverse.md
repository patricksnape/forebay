# Speech-to-video training input: TalkVerse

## What the canonical loader does
TalkVerse trains a Wan2.2-S2V-style model on clips of people talking. Its dataset class,
`VideoDatasetWithContextDynamicReso`, prepares each item in these steps:

1. It decodes every frame of the 25 fps video to a PIL image.
2. It picks the size bucket whose aspect ratio is nearest the first frame's, from its 720p table.
3. It draws a start frame between 0 and `frames - 145 - 40`, and keeps 145 frames: 73 frames of motion
   context followed by the 72 frames to generate.
4. It resizes each frame to cover the bucket, then crops the centre.
5. It decodes the whole audio track, averages the channels, resamples to 16 kHz, and keeps the 92,160 samples
   that start at `start / 25` seconds.
6. It loads the caption's text embedding, `[L, 4096]`, from a `.pt` file.
7. It draws a reference frame from the clip's window.

The entry imports this class from a clone of the TalkVerse repository, in `reference.py`.

## The forebay pipeline
```python
--8<-- "zoo/s2v_talkverse/forebay_loader.py"
```

- Each video's bucket and crop box are computed from the width and height in the manifest, without decoding
  anything. A list of sizes with `buckets=` gives every batch a single shape, and `crop=` selects the region of
  each video that covers its bucket's aspect ratio.
- A [`forebay.UnitTable`][forebay.UnitTable] with one unit per video sets the range of start times. A video too
  short for a clip has no unit, so it is never drawn.
- [`Pipeline.video`][forebay.Pipeline.video] decodes only the clip's frames.
  [`Pipeline.audio`][forebay.Pipeline.audio] reads the clip's audio, starting at its first frame.
  [`Pipeline.tensor`][forebay.Pipeline.tensor] without a rate reads the video's whole text embedding with the
  clip; `batch["context_len"]` gives each embedding's length.
- The reference frame is one of the delivered frames, chosen on the GPU.

## Checked against the canonical loader
`python zoo/s2v_talkverse/check.py DATASET_DIR TALKVERSE_REPO` runs TalkVerse's `__getitem__` on each clip that
forebay delivers, with TalkVerse's random start forced to forebay's. The data is a stand-in in TalkVerse's
layout: 64 Kinetics-400 clips with audio, at three aspect ratios, with synthetic embeddings.

| | result |
|---|---|
| clip starts in TalkVerse's range; short videos never drawn | 24 / 24 |
| bucket shape | 24 / 24 |
| pixels (PIL bilinear resize and crop, against the GPU's crop-box resize) | mean 1.30, worst clip 2.64 uint8 levels |
| reference frame | worst 2.52 uint8 levels |
| audio, 92,160 samples | equal below 6 kHz: median 0.07 %, worst 0.31 % |
| text embedding | 24 / 24 bit-identical |

Passing a third argument, a directory for a primed copy, runs the same check on data prepared by
[`prime_for`][forebay.prime_for]. It passes too. The pixels are then 1.58 levels from TalkVerse's on average,
which includes the rounding of the re-encode; the audio and the embeddings are unchanged.

## Throughput
The batch size is 1, TalkVerse's training batch. Everything is delivered on the GPU, and the clip is converted
to float in [0, 1], as TalkVerse delivers it. Figures are clips/s in steady state, the median of alternating
runs, on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), 32 GB of RAM and the data in the
page cache. [Performance](../performance/index.md) describes the method.

| | clips/s | RAM added / VRAM peak | first batch |
|---|---|---|---|
| TalkVerse dataset (3 workers) | 0.46 | +13.5 / 4.6 GB | 7.44 s |
| forebay as-is (NVDEC, 1 session) | 3.04 (x6.6) | +0.4 / 7.1 GB | 0.45 s |
| forebay as-is (CPU, 10 decoders) | 5.36 (x11.5) | +0.1 / 5.8 GB | 0.70 s |
| forebay primed (NVDEC, 1 session) | 3.17 (x6.8) | +0.4 / 7.1 GB | 0.47 s |
| forebay primed (CPU, 10 decoders) | 5.47 (x11.8) | +0.1 / 5.8 GB | 0.68 s |

Decoding sets the pace: one NVDEC session, or the CPU's 12 threads. Hybrid decode, which uses both at once,
reached 5.55 clips/s, no faster than the CPU alone, and it does not fit reliably in 8 GB of VRAM with these
clips.

Priming barely changes the figures here. The stand-in videos are already 720p, and every bucket needs all of
their pixels, so `prime_for` keeps them at their size and only re-encodes them with a keyframe interval
measured for these clips. With sources larger than the buckets, priming would store them at the buckets'
resolution, and the decoding work would shrink with them.

Each TalkVerse worker holds a whole decoded video and a float clip, about 2.5 GB, so more workers do not fit in
32 GB of RAM. On the 8 GB GPU, the benchmark sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Without it,
the float copy of each clip, 1.5 GB, fragments PyTorch's allocator until the decoder cannot allocate memory.

## Caveats
- The resamplers differ near the Nyquist frequency. torchaudio's default kernel, with 6 zero crossings and a
  cutoff of 0.99, rolls off from about 6 kHz. forebay's, with 16 zero crossings, keeps the band up to 8 kHz.
- A 145-frame clip at 720p takes about 400 MB as uint8 on the GPU, and the NVDEC path holds several such
  buffers. On an 8 GB GPU, use `decode=forebay.VideoDecode.CPU`, or NVDEC with
  `forebay.tuning.Video(sessions=1)`. The default, hybrid decode with 3 sessions, runs out of memory. A decoder
  that cannot allocate its memory stops the pipeline and reports why; a clip that fails to decode is counted
  in `batch["failures"]`.
- AAC audio encoded with perceptual noise substitution decodes differently in every decoder, because the
  decoder generates the noise itself. In those frequency bands, such audio differs from FFmpeg's decode.
