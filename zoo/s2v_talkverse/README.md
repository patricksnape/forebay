# Speech-to-video training input: TalkVerse (Wan2.2-S2V style)

Canonical: TalkVerse's own dataset class, `VideoDatasetWithContextDynamicReso` (snap-research/TalkVerse,
`wan/src/dataset_resolution_bins.py`), imported from a clone of the repository (its licence is non-commercial,
so nothing of it is copied here). Per item it decodes every frame of a 25 fps video to PIL, picks the size bucket
whose aspect is nearest the first frame's, draws a start in `0 .. frames - 145 - 40`, resizes and centre-crops 145
frames (73 of motion context + 72), decodes and resamples the whole audio track to 16 kHz mono and slices the
clip's 92,160 samples, loads the caption's T5 embedding from a `.pt`, and draws a reference frame from the window.

forebay (`forebay_loader.py`): the buckets come from the manifest's width / height (no decode); each eligible
video's span (frames 0 .. frames - 40) and crop box are an annotation set written once next to the dataset
(`annotate_clips`: a new manifest version, the videos untouched). `forebay.Plan(units=forebay.Clips(frames=145,
fps=25, within="clips-fasttalk-720", crop="box"), batching=forebay.Buckets(sizes=shapes, of=bucket))` places the
clips; `forebay.Video(audio=forebay.ClipAudio(rate=16000, mono=True, seconds=144 / 25))` decodes only the clip's
frames on the GPU and reads the clip's audio window, and `forebay.Tensor("context", dtype=forebay.DType.BFLOAT16,
shape=(None, 4096), pad=512)` reads the video's embedding with the clip.

Data (`prepare.py SOURCE_MP4_DIR OUT_DIR`): a stand-in in TalkVerse's layout from 64 Kinetics-400 val clips with
audio, at 960x720, 1280x720 and 720x960 so three buckets are used, with synthetic embeddings `[20..120, 4096]` bf16.

Check (`python zoo/s2v_talkverse/check.py OUT_DIR TALKVERSE_REPO`, 24 clips; TalkVerse's random start forced to
forebay's):
| | result |
|---|---|
| clip starts in TalkVerse's range; short videos never drawn | 24 / 24; 61 of 64 eligible |
| bucket shape | 24 / 24 |
| pixels (PIL bilinear + crop vs GPU crop box resize) | mean 1.30, worst clip 2.64 levels |
| reference frame (draw forced to frame 0) | worst 2.52 levels |
| audio, 92,160 samples | equal below 6 kHz: median 0.07%, worst 0.31% (below 2 kHz: 0.04%) |
| text embedding | 24 / 24 bit-identical |

Primed (`check.py OUT_DIR TALKVERSE_REPO PRIMED_DIR`; `prime_for` keeps the source size, which the buckets
need, and measures the GOP): every check passes; pixels mean 1.58, worst clip 3.22 levels (the re-encode); audio
and embeddings as above.

Throughput (`bench.py OUT_DIR TALKVERSE_REPO PRIMED_DIR`, batch 1, everything on the GPU, the clip as float in
[0, 1] as TalkVerse delivers it; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on the 8 GB GPU):
| | clips/s | RAM added / VRAM peak | first batch |
|---|---|---|---|
| TalkVerse dataset (3 workers) | 0.46 | +13.5 / 4.6 GB | 7.44 s |
| forebay (NVDEC, 1 session) | 3.04 (x6.6) | +0.4 / 7.1 GB | 0.45 s |
| forebay (CPU, 10 decoders) | 5.36 (x11.5) | +0.1 / 5.8 GB | 0.70 s |
| forebay primed (NVDEC, 1 session) | 3.17 (x6.8) | +0.4 / 7.1 GB | 0.47 s |
| forebay primed (CPU, 10 decoders) | 5.47 (x11.8) | +0.1 / 5.8 GB | 0.68 s |

Decode binds: one NVDEC session (more do not fit in 8 GB), or the CPU's 12 threads. Priming the stand-in changes
little (it is already 720p with a 1 s GOP); on sources larger than the buckets (1080p and up), priming stores the
bucket's resolution and the decode shrinks with it (not measured here).

Hybrid decode (NVDEC + CPU decoders, the default on a GPU), primed, 40 batches per setting:
| setting | clips/s |
|---|---|
| 1 session + 6 CPU decoders | 5.55 |
| 1 session + 8 CPU decoders | 5.18, 5.49, a failed clip in another run |
| 1 session + 4 CPU decoders, 2 or 3 sessions, the default | out of VRAM (a failed clip, or the float copy fails) |

Hybrid is no faster than CPU decode here and does not fit reliably: the NVDEC engine takes 7.0 GB of VRAM for these
clips against 2.3 GB for the CPU engine, next to the consumer's 1.5 GB float clip.

Gaps:
- FIXED: clip audio started at the drawn time, which falls between frames, so it was up to half a frame off the
  pixels. A clip's time is now its first frame's presentation time.
- FIXED: MP4 audio was placed by the container's timestamps, which muxers round (AAC frames listed as 1023 and
  1025 samples): cuts after such a packet were one sample off FFmpeg's decode. Samples are now placed by the
  decoder's count, recorded when the file is indexed.
- FIXED: priming planned the video's short side from the largest output side, x1.43 for any crop (here 1556 for
  720p sources: an upscale), and the encode scaled up to it. It now plans from each video's crop box and bucket,
  and the encode never scales up.
- FIXED: a primed pipeline kept the source's per-video buckets, crop boxes (in source pixels) and clip
  spans, while the primed rows are reordered and the videos rescaled; they now follow their rows, boxes scaled.
  The GOP measurement's sample pipeline dropped the tensor columns it cannot read.
- FIXED: a tensor column beside a video was one windowed tensor; several columns, and whole-row tensors (the
  caption embedding), now come with the clip.
- OPEN (small): the resamplers differ near Nyquist: torchaudio's default kernel (6 zero crossings, cutoff 0.99)
  rolls off from about 6 kHz, forebay's (16 crossings) at 8 kHz.
- FIXED: an NVDEC session that could not allocate its zero clip (a batch's size, 400 MB here), or a CPU decoder
  that could not start, exited without a word: the engine ran on fewer decoders or stopped with "engine stopped". It
  now stops with the reason ("NVDEC thread failed: allocating its 394 MiB zero clip ...").
- OPEN: the NVDEC engine's VRAM for long high-resolution clips (+7.0 GB with one session, batch 1, vs +2.3 GB on
  the CPU path): the default decode (hybrid, 3 sessions) does not fit an 8 GB GPU with these clips; use CPU decode
  or one session. A failed clip in a batch of 1 is delivered zeroed (counted in `failures`).
- Data: the stand-in is encoded without AAC noise substitution, whose noise each decoder generates itself, and
  with contiguous audio timestamps (TalkVerse concatenates decoded samples and ignores gaps). TalkVerse asserts a
  clip's audio is not all zeros and catches `av.AVError`, which PyAV 14+ no longer has, so silent sources are
  left out.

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
