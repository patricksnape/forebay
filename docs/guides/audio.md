# Audio

When recordings differ in length, a batch contains both audio and padding.
[`forebay.Audio`][forebay.Audio] gives you the waveform and the number of
samples to use from each row. For audio that accompanies a video, see
[With video](#with-video).

The examples use PyTorch on the CPU. Run this setup once in an empty directory.
It needs FFmpeg on your path. It creates 24 FLAC files, each one to six seconds
long, and indexes them in `data/ads`.

<details markdown="1">
<summary>Generate the example recordings</summary>

```python
--8<-- "snippets/make_toy_ads.py"
```

</details>

## An audio dataset

Read the first three files in order. They last one, two and three seconds.
At 16 kHz, the longest recording contains 48,000 samples.

```python
--8<-- "snippets/audio_dataset.py:whole"
```

```text
whole   (3, 48000) torch.float32 length [16000, 32000, 48000]
```

All three rows have room for 48,000 samples. Only the first 16,000 values
in the first row come from the file. Forebay fills the rest with zeros.
Use `batch["length"]` to exclude the padding from a loss or a metric.
A zero in the waveform itself could be silence.

By default `Audio` reads the `audio` column and mixes each recording down
to one channel. Set `mono=False` for two channels. The shape then changes
from `(batch, samples)` to `(batch, 2, samples)`.

### Take a fixed window or cap the length

For a model that expects a fixed input size, use [`Spans`][forebay.Spans].
Here a 1.5-second window at 8 kHz gives 12,000 values per row.

```python
--8<-- "snippets/audio_dataset.py:window"
```

```text
window  (3, 12000) length [8000, 12000, 12000]
```

The one-second recording needs 4,000 zeros. The other two recordings are
long enough to supply a full window.

If you only want to limit the longest recording, set `max_seconds`.
The default limit for whole recordings is 30 seconds. Here the limit is
two seconds at 16 kHz.

```python
--8<-- "snippets/audio_dataset.py:cap"
```

```text
capped  (3, 32000) length [16000, 32000, 32000]
capped  (3, 32000) length [32000, 32000, 32000]
```

### Where a span starts

`batch["start"]` is the time in seconds at which each clip starts in its
recording, as it is for video. `batch["start_sample"]` is the same position in
samples at the output rate. To align a transcript with a clip, use `start` and
divide `batch["length"]` by the rate to get the duration. Whole recordings
start at zero.

For `Spans(seconds=...)` the plan uses the row's `duration` and the sample's
[draw key](../concepts/randomness.md) to choose a start. Other sources can
then read the same interval. Use `draws=forebay.Draws.PER_ROW` to take the
same window each epoch. If the recording is shorter than the recorded
duration, Forebay can move the start earlier and issue a warning.

Without `duration`, the audio decoder chooses a start after decoding the
file. A [custom decoder](custom-formats.md) alongside it needs the start
in advance, so supply durations when combining the two.

## Budget batching

A batch with one long recording and many short ones can be mostly padding.
To group recordings of similar lengths, use `forebay.Buckets(seconds=[2, 4, 6])`.
To vary the number of recordings in each batch as well, use [`forebay.Budget`][forebay.Budget].

This example allows up to eight recordings per batch and budgets 12 seconds
of audio including padding. Each batch comes from a single duration range.

```python
--8<-- "snippets/audio_budget.py"
```

```text
step 0: bucket 2, 2 clips x 5 s padded = 10 s, lengths [64000, 80000]
step 1: bucket 2, 2 clips x 5 s padded = 10 s, lengths [80000, 64000]
step 2: bucket 1, 4 clips x 3 s padded = 12 s, lengths [48000, 48000, 32000, 48000]
step 3: bucket 3, 2 clips x 6 s padded = 12 s, lengths [96000, 96000]
```

At step 0 the recordings last four and five seconds. Padding the shorter
one makes the batch cost ten seconds. Adding another recording would cost
at least fifteen. At step 2 four recordings fit because the longest lasts
only three seconds.

**A recording longer than the budget gets a batch of its own.** If a single
recording could exhaust memory, limit its length with `Spans` as well.

| Setting | When to use it |
|---|---|
| `padded=True` (default) | Count the longest duration times the number of recordings. |
| `padded=False` | Count only the sum of the durations. The output still includes padding. |
| `quadratic=q` | Charge `d + d**2 / q` for a recording of `d` seconds when longer sequences cost more to process. |
| `bucket_seconds` | Set a separate budget for each duration range. |

By default, leftover recordings carry into the next epoch. Use
`last=forebay.Last.PARTIAL` to finish each epoch with smaller batches.
Each rank gets its own batch, with at most `plan.local_batch_size` recordings.
A rank with no recordings left gets an empty batch in the last step.
**Resume a budgeted plan with the same number of ranks.** Changing that
number changes how the recordings fit into batches.

See the [LibriSpeech example](../examples/asr_lhotse.md) for a comparison
with Lhotse's `DynamicBucketingSampler`.

## With video

To get the sound that accompanies a clip, pass [`ClipAudio`][forebay.ClipAudio]
to `forebay.Video`. The audio starts at the presentation time of the first
selected frame. This example reads the sound for one second of video, first
in mono at 16 kHz and then in stereo at 8 kHz. It uses the videos that the
[video setup](video.md#the-smallest-pipeline) creates.

```python
--8<-- "snippets/audio_video.py"
```

```text
video (2, 8, 3, 32, 32) audio (2, 1, 16000) torch.float32
audio (2, 2, 8000)
```

Video clips always have a channel axis, even for mono. The last dimension
is `round(seconds * rate)`. For a fixed frame rate the default duration is
`frames / fps`. With `Clips(spread=...)` the spread supplies the duration.
Set `seconds` explicitly for a frame stride, offsets or bucketed frame counts.

## Limits

- Duration buckets and budgets need a numeric `duration` column in seconds.
  `forebay.index.files` and `forebay.index.table` record it for local audio
  files, as does `forebay.writer.Audio`. For S3, include it in your table.
- Forebay decodes audio on the CPU, then sends it to the
  [output device](../getting-started/outputs.md). For repeated recordings,
  `forebay.tuning.Pools(decoded_pool_mb=...)` can keep decoded audio in host memory.
- Each video clip gets one fixed audio window. For recordings of different
  lengths, use an audio dataset.
- Supported formats include WAV, FLAC, MP3, Ogg (Vorbis and Opus), M4A and
  MP4 (AAC and ALAC), Matroska, WebM, AIFF and CAF. For an unsupported
  audio codec in a video, such as AC-3, use
  `forebay.ingest.video(transcode_audio=forebay.Codec.FLAC)`
  [when writing the dataset](ingest.md).
