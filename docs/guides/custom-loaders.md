# Bring your own loader

forebay's lanes decode images, video, audio, tensors and tokens natively. Data in a format no lane reads, or a
loader you already trust, still has a path in. This page covers four, from the fastest to train with:

| Your data | Path | Training reads |
|---|---|---|
| a loader you have (a torch `Dataset`, any iterable) | [convert it once](#convert-an-existing-loader) with `forebay.index.from_loader` | forebay's native lanes |
| one sample at a time, in Python | [`.python(fn)`](#per-sample-python) on forebay's threads | your function's output |
| a batch at a time, in a `.map` | [`.raw_bytes(column)`](#whole-batches-of-bytes) | each sample's bytes |
| a format worth a native lane | a pull request with a lane | forebay's native lanes |

All four keep the plan: the shuffle, weights, ranks, resume, `item_at` and `plan_view` work as they do for the
built-in lanes. What each must get right is randomness ([Randomness](../concepts/randomness.md)): a random
draw has to come from the sample's draw key, not from a generator whose state depends on what ran before.

## Convert an existing loader

[`forebay.index.from_loader`][forebay.index.from_loader] runs an existing loader once and writes every sample to
a forebay dataset under a schema you give: [`writer.Tensor`][forebay.writer.Tensor] for arrays,
[`writer.Image`][forebay.writer.Image] for images (PNG, lossless, unless you choose another codec),
[`writer.Video`][forebay.writer.Video] for clips (uint8 RGB frames `(T, H, W, 3)`, encoded to H.264 with x264 in
the `ffmpeg` program, or with NVENC on the GPU), [`writer.Audio`][forebay.writer.Audio] for waveforms (int16 or float32, encoded as FLAC),
[`writer.Blob`][forebay.writer.Blob] for bytes, [`writer.List`][forebay.writer.List], NumPy number types, and
[`writer.Category`][forebay.writer.Category], [`writer.Text`][forebay.writer.Text] or `str` for strings.
Training then reads the result with forebay's lanes. A loader that decodes slowly pays that cost once instead of
every epoch.

Only the deterministic part of a loader belongs in the dataset: reading and decoding. A random augmentation inside
`__getitem__` would be frozen into the data, the same crop every epoch. `from_loader` checks: it reads its first
samples twice (an iterable, from the start twice) and refuses to write a loader whose values change, naming the
global generators that moved. Move the randomness out of the loader and into training, where forebay draws it per
sample:

```python
--8<-- "snippets/custom_from_loader.py"
```

```text
from_loader: sample 0 gives other values for ['scan'] when asked again; the global generators of ['numpy.random'] moved while it ran
(8, 16, 16) [0, 3, 0, 3, 2, 2, 1, 0]
```

Volumes and token streams have layouts of their own, and two schemas write them: an `image`
[`writer.Volume()`][forebay.writer.Volume] and a `label` `writer.Volume(label=True)` write a volume dataset for
[`.patches`][forebay.Pipeline.patches], and a [`writer.Tokens()`][forebay.writer.Tokens] column (with a
[`writer.LossMask()`][forebay.writer.LossMask]) writes each sample as one document of Megatron shards for
[`.tokens`][forebay.Pipeline.tokens].

A sample is a dict of the schema's columns, or a tuple with `names=`. `workers=` reads the samples in several
processes (through torch's DataLoader, in order). An iterable that can be read only once cannot be checked: pass
`deterministic=True` when its samples carry no random augmentation. To change the stored format later, for
example to store images smaller or as JPEG, prime the dataset ([Priming](../concepts/priming.md)).

## Per-sample Python

[`.python(fn)`][forebay.Pipeline.python] calls your function on each sample, on forebay's worker threads, with the
sample's blob columns (zero-copy views) and its draw key, `sample["draw"]`. It is the path for a decoder or an
augmentation library that works one sample at a time. A library object that keeps its own generator, such as an
Albumentations `Compose`, is reseeded from the sample's key for every sample, so each worker thread needs its own:
`worker_init` builds one per thread and passes it to `fn`, like a torch DataLoader's `worker_init_fn`:

```python
--8<-- "snippets/custom_albumentations.py"
```

```text
(8, 32, 32, 3) uint8 the same with 1 and 8 threads: True
```

A library that draws from the process's global generators (torchvision's random transforms, `numpy.random`) runs
inside `forebay.random.Random(sample["draw"]).seeded()`, which seeds them per sample under a lock. The
[Randomness](../concepts/randomness.md#other-libraries) page has the table for each kind of library.

## Whole batches of bytes

[`.raw_bytes(column)`][forebay.Pipeline.raw_bytes] delivers a blob column as `batch[column]`, a list of `bytes`
per batch, for a `.map` that works on the whole batch: a decoder of your own, or one that hands the payloads to a
GPU kernel. It runs alone or beside an image or tensor lane, whose batch holds the same samples:

```python
--8<-- "snippets/custom_raw_bytes.py"
```

```text
[14.0, 7.0, 11.0, 9.0] [3, 2, 3, 1]
```

A `.map` draws its randomness from `forebay.random.Random(batch["draw"])`: one row of draws per sample.

## A native lane

When a format is common enough that converting it costs real time, a native lane is the right answer: decoding in
Rust, planned reads, no Python per sample. A format whose rows decode one at a time on the CPU needs only a decoder:
[Writing a lane for a new data type](extension-lanes.md) shows one, a point-cloud lane, end to end. For anything
more (GPU decoding, joins with other lanes), the design notes in [Design](../concepts/design.md) and the existing
lanes are the starting point: the video lane under `crates/forebay-engine/src/`, and the format crates
`crates/forebay-image` (the image and patch lanes), `crates/forebay-tensor`, `crates/forebay-tokens`,
`crates/forebay-audio` and `crates/forebay-zarr`. Open an
issue first to agree on the shape.
