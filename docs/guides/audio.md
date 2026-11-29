# Audio

[`Pipeline.audio`][forebay.Pipeline.audio] decodes audio into zero-padded `float32` batches. It works
two ways: as the audio track of each [video](video.md) clip, or on its own for a dataset of audio files
(speech utterances, sound events). Audio is decoded on the CPU, downmixed and resampled to `rate`, then moved to the GPU
(on the CPU path, [without a GPU](../getting-started/outputs.md), the batch is laid out in host memory instead:
the same samples, NumPy or CPU tensors). Decoded containers:
WAV, FLAC, MP3, Ogg (Vorbis, Opus), M4A / MP4 (AAC, ALAC), Matroska / WebM, AIFF and CAF.

## With video

```python
--8<-- "snippets/audio_video.py"
```

```text
video (2, 8, 3, 32, 32) audio (2, 1, 16000) torch.float32
audio (2, 2, 8000)
```

After `.video(...)` the audio is the clip's own window, sample-accurate from its start:
`batch["audio"]` is `float32 [B, C, S]` with `S = seconds * rate`. `seconds` defaults to the clip's
duration, `frames / fps`. With `stride`, `offsets` or `spread` the clip's duration is not `frames / fps`,
so `seconds` must be given (the lane raises an error without it). `mono=False` gives two channels. The audio comes from the same file as the video
(the toy mp4s have an AAC track).

## An audio dataset

A dataset whose blob column `audio` holds one audio file per row (the toy FLAC files here, indexed with
`index_table(..., files={"audio": File()})` plus an integer `duration` column; see `make_toy_video.py` in
[Video](video.md)):

```python
--8<-- "snippets/audio_dataset.py"
```

```text
whole   (3, 48000) torch.float32 length [16000, 32000, 48000]
window  (3, 12000) length [8000, 12000, 12000]
capped  (3, 32000) length [16000, 32000, 32000]
capped  (3, 32000) length [32000, 32000, 32000]
```

`batch["audio"]` is `float32 [B, T]` (mono) or `[B, 2, T]`, zero-padded to the batch's longest clip, and
`batch["length"]` `int64 [B]` the sample counts, so a mask is `arange(T) < length[:, None]`.

| argument | effect |
|---|---|
| `rate` | resample to this rate (16 kHz default) |
| `mono` | downmix to one channel; `False`: two |
| `seconds` | a random window of exactly that many seconds per clip (shorter clips padded); `None`: whole clips |
| `max_seconds` | longer clips are cut to this (30 s default) |
| `buckets` | duration edges in seconds, e.g. `(4, 8, 12, 16)`: every batch holds clips of one duration range, which cuts padding (needs a numeric `duration` column in seconds, integer or float). Resume stays exact |
| `blob` | the blob column of the audio files (`"audio"`) |
| `budget` | a [`forebay.Budget`][forebay.Budget]: batches of varying size |

`forebay.Tuning(pools=forebay.tuning.Pools(decoded_pool_mb=...))` keeps decoded clips in host memory for repeated rows; off by default.

## Budget batching

For ASR you want batches that hold about the same amount of audio, not the same number of clips:
twenty 2 s utterances and four 30 s ones should be one batch each. [`forebay.Budget`][forebay.Budget] does
what Lhotse's `DynamicBucketingSampler` does: each batch holds clips of one duration bucket, as many as
fit in `seconds`, up to `Plan.batch` clips.

```python
--8<-- "snippets/audio_budget.py"
```

```text
step 0: bucket 2, 2 clips x 5 s padded = 10 s, lengths [64000, 80000]
step 1: bucket 2, 2 clips x 5 s padded = 10 s, lengths [80000, 64000]
step 2: bucket 1, 4 clips x 3 s padded = 12 s, lengths [48000, 48000, 32000, 48000]
step 3: bucket 3, 2 clips x 6 s padded = 12 s, lengths [96000, 96000]
step 4: bucket 2, 2 clips x 5 s padded = 10 s, lengths [80000, 64000]
step 5: bucket 0, 4 clips x 1 s padded = 4 s, lengths [16000, 16000, 16000, 16000]
```

The batch size varies per step (2, 4, 2, 4 clips here), `batch["audio"]` is padded to the batch's longest
clip, and the padded size never exceeds the budget (a hard ceiling, unlike Lhotse, which may overshoot
when the last clip is the longest). Options of `Budget`:

| field | |
|---|---|
| `seconds` | the budget per batch |
| `padded` | `True` (default): clips x the longest clip (Lhotse `TimeConstraint`); `False`: the summed seconds |
| `quadratic` | a clip of `d` seconds counts `d + d² / quadratic` |
| `bucket_seconds` | one budget per bucket instead of `seconds` |
| `flush_epochs` | an epoch's leftover queues become partial batches instead of waiting to fill |

Batches are deterministic and resumable like any plan; each rank takes its own batch of a step, so the
global batch size varies. Per `zoo/asr_lhotse`, budget batching is implemented on the audio lane; image and video lanes batch by
count.

`zoo/asr_lhotse` checks it against Lhotse on LibriSpeech train-clean-100 (28,539 utterances, 200 s
budget, 10 duration bins): batches per epoch 2,035 vs 2,038, mean batch size 14.02 vs 14.0, padding
overhead 7.8% vs 7.9%. Throughput on 100 h of 16 kHz FLAC (12 cores): 1,030 clips/s for Lhotse
(`collate_audio`, 12 workers), 2,477 clips/s forebay as-is, 2,613 tuned (`zoo/README.md`).

## Limits

- Audio decode is CPU only; `threads` (and `forebay.tune`) set how many threads decode.
- `buckets` needs a numeric `duration` column (integer or float seconds) in the manifest; there is no on-the-fly duration probing
  for audio datasets as there is for [video folders](video.md#folders-of-videos-with-no-ingest).
- With video, the audio is always one window per clip; no variable-length audio next to a fixed clip.
- Codecs forebay cannot decode (for example AC-3) are flagged at ingest; `ingest_lance
  --transcode-audio flac|aac` remuxes them ([Getting data in](ingest.md)).
