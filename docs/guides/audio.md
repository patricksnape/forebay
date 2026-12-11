# Audio

[`Pipeline.audio`][forebay.Pipeline.audio] decodes audio into zero-padded `float32` batches. It works in
two ways: as the audio track of each [video](video.md) clip, or on its own for a dataset of audio files
such as speech utterances or sound events. Audio is decoded on the CPU, downmixed and resampled to the
output rate, and then moved to the GPU. On the CPU path, [without a GPU](../getting-started/outputs.md),
the batch is laid out in host memory instead, with the same samples, as NumPy arrays or CPU tensors.

The lane decodes WAV, FLAC, MP3, Ogg (Vorbis, Opus), M4A and MP4 (AAC, ALAC), Matroska and WebM, AIFF and
CAF.

## With video

```python
--8<-- "snippets/audio_video.py"
```

```text
video (2, 8, 3, 32, 32) audio (2, 1, 16000) torch.float32
audio (2, 2, 8000)
```

The audio window starts at the presentation time of the first frame shown. Forebay locates samples
by counting from the start of the decoded audio track. This keeps the waveform aligned even when
the container rounds packet timestamps.

`batch["audio"]` has shape `(B, C, S)`, where `S = round(seconds * rate)`. By default `C` is 1.
Set `mono=False` for stereo. The first example requests one second at 16 kHz, so each clip has
16,000 samples. For fixed-rate video without shape buckets, the default duration is `frames / fps`.
For `spread` sampling, it is the spread in seconds. With a frame stride, offsets, or bucketed
fixed-rate video, set `seconds` explicitly.

## An audio dataset

The dataset here has a blob column `audio` with one audio file per row. It holds the toy FLAC files,
indexed with `index_table(..., files={"audio": File()})` plus an integer `duration` column; see
`make_toy_video.py` in [Video](video.md).

```python
--8<-- "snippets/audio_dataset.py"
```

```text
whole   (3, 48000) torch.float32 length [16000, 32000, 48000]
window  (3, 12000) length [8000, 12000, 12000]
capped  (3, 32000) length [16000, 32000, 32000]
capped  (3, 32000) length [32000, 32000, 32000]
```

`batch["audio"]` is `float32 [B, T]` for mono or `[B, 2, T]` for two channels, zero-padded to the
batch's longest clip. `batch["length"]` is an `int64 [B]` array of sample counts, so a mask is
`arange(T) < length[:, None]`.

| argument | effect |
|---|---|
| `rate` | resamples to this rate (16 kHz default) |
| `mono` | downmixes to one channel; `False` gives two |
| `seconds` | takes a random window of exactly this many seconds per clip, padding shorter clips; `None` takes whole clips |
| `max_seconds` | cuts longer clips to this length (30 s default) |
| `buckets` | duration edges in seconds, such as `(4, 8, 12, 16)`. Every batch holds clips of one duration range, which cuts padding. Needs a numeric `duration` column in seconds, integer or float. Resume stays exact |
| `blob` | the blob column of the audio files (`"audio"`) |
| `budget` | a [`forebay.Budget`][forebay.Budget], for batches of varying size |

A decoded pool, `forebay.Tuning(pools=forebay.tuning.Pools(decoded_pool_mb=...))`, keeps decoded clips in
host memory for repeated rows. It is off by default.

## Budget batching

For ASR you want batches that hold about the same amount of audio, not the same number of clips. Twenty
2 s utterances should make one batch, and so should four 30 s ones. [`forebay.Budget`][forebay.Budget]
does what Lhotse's `DynamicBucketingSampler` does. Each batch holds clips of one duration bucket, as many
as fit in the budget's seconds, up to `Plan.local_batch_size` clips.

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

The batch size varies per step, here 2, 4, 2 and 4 clips, and `batch["audio"]` is padded to the batch's
longest clip. The padded size never exceeds the budget. It is a hard ceiling, unlike Lhotse's, which may
overshoot when the last clip is the longest. `Budget` has these fields:

| field | |
|---|---|
| `seconds` | the budget per batch |
| `padded` | `True` (default): the number of clips times the longest clip (Lhotse `TimeConstraint`); `False`: the summed seconds |
| `quadratic` | a clip of `d` seconds counts as `d + d² / quadratic` |
| `bucket_seconds` | one budget per bucket instead of `seconds` |
| `flush_epochs` | turns an epoch's leftover queues into partial batches instead of waiting for them to fill; with several ranks, a rank left without a batch in an epoch's last step gets an empty one, so distributed metrics count each clip once |

Batches are deterministic and resumable, like any plan. Each rank takes its own batch of a step, so the
global batch size varies. Per `zoo/asr_lhotse`, budget batching is implemented on the audio lane, and the
image and video lanes batch by count.

`zoo/asr_lhotse` checks budget batching against Lhotse on LibriSpeech train-clean-100 (28,539 utterances,
200 s budget, 10 duration bins). It gives 2,035 batches per epoch against 2,038, a mean batch size of
14.02 against 14.0, and a padding overhead of 7.8% against 7.9%. On 100 h of 16 kHz FLAC with 12 cores,
Lhotse (`collate_audio`, 12 workers) reaches 1,030 clips/s, forebay 2,477 clips/s as it is, and 2,613
clips/s tuned (`zoo/README.md`).

## Limits

- Audio decodes on the CPU only. The `threads` setting, and `forebay.tune`, decide how many threads
  decode.
- Duration buckets need a numeric `duration` column, in integer or float seconds, in the manifest. Audio
  datasets have no on-the-fly duration probing of the kind
  [video folders](video.md#folders-of-videos-with-no-ingest) have.
- With video, the audio is always one window per clip. Variable-length audio next to a fixed clip is not
  available.
- Codecs forebay cannot decode, such as AC-3, are flagged at ingest. `ingest_video
  --transcode-audio flac|aac` remuxes them ([Getting data in](ingest.md)).
