# Speech-to-video training input: TalkVerse

## What the canonical loader does
TalkVerse trains a Wan2.2-S2V-style model on talking-person clips. Its dataset class,
`VideoDatasetWithContextDynamicReso`, works per item:

- decodes every frame of the 25 fps video to PIL;
- picks the size bucket whose aspect ratio is nearest the first frame's (the 720p table);
- draws a start in `0 .. frames - 145 - 40` and keeps 145 frames: 73 of motion context and 72 to generate;
- resizes each frame to cover the bucket and centre-crops it;
- decodes the whole audio track, averages the channels, resamples to 16 kHz and slices the clip's 92,160 samples
  from `start / 25` seconds;
- loads the caption's text embedding `[L, 4096]` from a `.pt` file;
- draws a reference frame from the clip window.

The entry imports the class from a clone of the TalkVerse repository (`reference.py`).

## The forebay pipeline
```python
--8<-- "zoo/s2v_talkverse/forebay_loader.py"
```

- Each video's bucket and crop box come from the manifest's width and height, without decoding. A list `size`
  with `buckets=` gives every batch one shape; `crop=` gives the region that covers the bucket's aspect.
- A [`forebay.UnitTable`][forebay.UnitTable] with one unit per long-enough video sets the start range. Shorter
  videos have no unit, so they are never drawn.
- [`Pipeline.video`][forebay.Pipeline.video] decodes only the clip's frames on the GPU.
  [`Pipeline.audio`][forebay.Pipeline.audio] reads the clip's audio window, starting at its first frame.
  [`Pipeline.tensor`][forebay.Pipeline.tensor] without a rate reads the video's whole text embedding with the clip,
  ragged with `batch["context_len"]`.
- The reference frame is one of the delivered frames, picked on the GPU.

## Checked against the canonical loader
`python zoo/s2v_talkverse/check.py DATASET_DIR TALKVERSE_REPO` runs TalkVerse's `__getitem__` on each clip forebay
delivers, with its random start forced to forebay's. The data is a stand-in in TalkVerse's layout: 64
Kinetics-400 clips with audio at three aspect ratios, and synthetic embeddings.

| | result |
|---|---|
| clip starts in TalkVerse's range; short videos never drawn | 24 / 24 |
| bucket shape | 24 / 24 |
| pixels (PIL bilinear and crop vs GPU crop-box resize) | mean 1.30, worst clip 2.64 uint8 levels |
| reference frame | worst 2.52 uint8 levels |
| audio, 92,160 samples | equal below 6 kHz: median 0.07 %, worst 0.31 % |
| text embedding | 24 / 24 bit-identical |

## Throughput
Batch 1 (TalkVerse's training batch), everything on the GPU, the clip as float in [0, 1] as TalkVerse delivers it.
Figures are clips/s in steady state, the median of alternating runs, on an RTX 2060 SUPER (8 GB) with a Ryzen 5
3600 (6 cores, 12 threads), 32 GB of RAM and the data in the page cache. [Performance](../performance/index.md)
describes the method.

| | clips/s | RAM added / VRAM peak | first batch |
|---|---|---|---|
| TalkVerse dataset (3 workers) | 0.46 | +13.5 / 4.6 GB | 7.44 s |
| forebay as-is (NVDEC, 1 session) | 3.04 (x6.6) | +0.4 / 7.1 GB | 0.45 s |
| forebay as-is (CPU, 10 decoders) | 5.36 (x11.5) | +0.1 / 5.8 GB | 0.70 s |
| forebay primed (NVDEC, 1 session) | 3.17 (x6.8) | +0.4 / 7.1 GB | 0.47 s |
| forebay primed (CPU, 10 decoders) | 5.47 (x11.8) | +0.1 / 5.8 GB | 0.68 s |

Decode is the limit: one NVDEC session, or the CPU's 12 threads. Hybrid decode, both at once, reached 5.55
clips/s, no faster than CPU decode, and does not fit the 8 GB GPU reliably with these clips. [`prime_for`][forebay.prime_for] keeps these 720p videos at their size, because
the buckets need every pixel, and re-encodes them with a keyframe interval measured for the clips. On sources
larger than the buckets, it stores the bucket's resolution, and the decode work shrinks with it. The check passes
on the primed dataset too: pixels are 1.58 levels from TalkVerse's on average, the re-encode's rounding
included, and the audio and embeddings are unchanged.

On the 8 GB GPU the benchmark sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: the float copy of each
clip (1.5 GB) otherwise fragments PyTorch's allocator and starves the decoder. Each TalkVerse worker holds a whole
decoded video and a float clip, about 2.5 GB, so more workers do not fit in 32 GB.

## Caveats
- The resamplers differ near the Nyquist frequency. torchaudio's default kernel (6 zero crossings, cutoff 0.99)
  rolls off from about 6 kHz; forebay's (16 zero crossings) keeps the band up to 8 kHz.
- A 145-frame clip at 720p is about 400 MB as uint8 on the GPU, and the NVDEC path holds several such buffers.
  On an 8 GB GPU, use `decode=forebay.VideoDecode.CPU` (10 decoders here) or NVDEC with
  `forebay.tuning.Video(sessions=1)`; the default (hybrid, 3 sessions) runs out of memory. A decoder that cannot
  allocate its memory stops the pipeline with the reason; a clip that fails to decode counts in
  `batch["failures"]`.
- AAC with perceptual noise substitution decodes differently in every decoder, because the decoder generates the
  noise. Clips encoded that way differ from FFmpeg's decode in those bands.
