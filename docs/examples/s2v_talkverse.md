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

## The Forebay pipeline
```python
--8<-- "zoo/s2v_talkverse/forebay_loader.py"
```

- Each video's bucket and crop box are computed from the width and height in the manifest, without decoding
  anything. The shapes in `Plan(batching=forebay.Buckets(sizes=...))` give every batch a single shape, and the plan's
  `crop=` box selects the region of each video that covers its bucket's aspect ratio.
- An annotation set with one span per video sets the range of start times (`forebay.Clips(within=...)`). A
  video too short for a clip has no span, so it is never drawn.
- [`forebay.Video`][forebay.Video] decodes only the clip's frames.
  [`forebay.ClipAudio`][forebay.ClipAudio] reads the clip's audio, starting at its first frame.
  [`forebay.Tensor`][forebay.Tensor] without a rate reads the video's whole text embedding with the
  clip; `batch["context_len"]` gives each embedding's length.
- The reference frame is one of the delivered frames, chosen on the GPU.

## Checked against the canonical loader
`python zoo/s2v_talkverse/check.py DATASET_DIR TALKVERSE_REPO` runs TalkVerse's `__getitem__` on each clip that
Forebay delivers, with TalkVerse's random start forced to Forebay's. The data is a stand-in in TalkVerse's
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
[`prime_for`][forebay.priming.prime_for]. It passes too. The pixels are then 1.58 levels from TalkVerse's on average,
which includes the rounding of the re-encode; the audio and the embeddings are unchanged.

## Throughput
The batch size is 1, TalkVerse's training batch. Everything is delivered on the GPU, and the clip is converted
to float in [0, 1], as TalkVerse delivers it. Figures are clips/s in steady state, the median of alternating
runs, on an A100-SXM4-40GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the
page cache. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| TalkVerse dataset (3 workers) | 0.60/s |  | 22.8 GB | 2.9 GB | 6.86 s |
| Forebay (NVDEC) | 7.33/s | x12.1 | 0.3 GB | 8.0 GB | 0.38 s |
| Forebay (CPU) | 6.98/s | x11.6 | 0.2 GB | 4.9 GB | 0.57 s |
| Forebay primed (NVDEC) | 7.57/s | x12.5 | 0.3 GB | 6.9 GB | 0.38 s |
| Forebay primed (CPU) | 7.41/s | x12.3 | 0.2 GB | 5.0 GB | 0.57 s |

Decoding sets the pace: one NVDEC session, or the CPU decoders. The bench keeps NVDEC at one session, which
is what fits an 8 GB GPU with these clips; on the A100 the NVDEC path takes 8.0 GB of VRAM.

Priming barely changes the figures here. The stand-in videos are already 720p, and every bucket needs all of
their pixels, so `prime_for` keeps them at their size and only re-encodes them with a keyframe interval
measured for these clips. With sources larger than the buckets, priming would store them at the buckets'
resolution, and the decoding work would shrink with them.

Each TalkVerse worker holds a whole decoded video and a float clip, about 2.5 GB, so more workers do not fit in
32 GB of RAM. On the 8 GB GPU, the benchmark sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Without it,
the float copy of each clip, 1.5 GB, fragments PyTorch's allocator until the decoder cannot allocate memory.

## Caveats
- The resamplers differ near the Nyquist frequency. torchaudio's default kernel, with 6 zero crossings and a
  cutoff of 0.99, rolls off from about 6 kHz. Forebay's, with 16 zero crossings, keeps the band up to 8 kHz.
- A 145-frame clip at 720p takes about 375 MiB as uint8 on the GPU, and the loader holds several. On the
  8 GB desktop GPU, the loader alone added 6.9 GB at its default (hybrid decode, 3 NVDEC sessions), 3.6 GB
  with `forebay.tuning.Video(sessions=1)` and 2.7 GB with `decode=forebay.VideoDecode.CPU`. The default fits
  on its own, but not beside a training step that holds the 1.5 GB float copy of a clip, as the benchmark
  does: there, use one session or CPU decoding. A decoder that cannot allocate its memory stops the pipeline
  and reports why; a clip that fails to decode is counted in `batch["failures"]`.
- AAC audio encoded with perceptual noise substitution decodes differently in every decoder, because the
  decoder generates the noise itself. In those frequency bands, such audio differs from FFmpeg's decode.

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
