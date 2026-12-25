# Bring your own loader

Forebay reads images, video, audio, tensors and tokens natively. What if your data is in
some other format, or you have a loader you already trust? There are four ways to bring it
in.

| You have | Use | What training runs |
|---|---|---|
| A loader, such as a torch `Dataset` or any iterable | [Convert it once](#convert-an-existing-loader) with `forebay.ingest.from_loader` | Forebay's native sources |
| A Python function for one sample | [`forebay.Python(fn)`](#per-sample-python) | Your function, on Forebay's threads |
| A Python function for a whole batch | [`forebay.Bytes(column)`](#whole-batches-of-bytes) and a `.map` | Your function, on each batch's bytes |
| A format worth decoding natively | [A decoder](#a-native-decoder), as a pull request | Forebay's native sources |

The first is usually the fastest to train with, so start there.

Shuffling, weights, ranks, resuming, `item_at` and `plan.view` work the same way in all
four. Your code has one responsibility: its random numbers. A random draw must come from
the sample's *draw key*, a number Forebay gives to each use of a sample. A generator whose
state depends on what ran before gives different results from run to run.
[Randomness](../concepts/randomness.md) explains why.

## Convert an existing loader

[`forebay.ingest.from_loader`][forebay.ingest.from_loader] runs your loader once and
writes every sample to a Forebay dataset. If your loader is slow to decode, you pay for
that once and not in every epoch.

### Leave random augmentation out

Convert only the part of the loader that always gives the same result, which is reading
and decoding. If `__getitem__` also takes a random crop, the dataset would store that one
crop, and every epoch would see it.

`from_loader` checks for this. It reads the first samples twice, and refuses to write if
the values change. In this example, the first loader adds random noise and is refused. The
second leaves the noise to training, where Forebay draws it for each sample.

```python
--8<-- "snippets/custom_from_loader.py"
```

```text
from_loader: sample 0 gives other values for ['scan'] when asked again; the global generators of ['numpy.random'] moved while it ran
(8, 16, 16) [0, 3, 0, 3, 2, 2, 1, 0]
```

The error names the sample, the column and the global generator that moved, which tells
you where to look.

For an iterable, `from_loader` starts it twice to compare. An iterable that you can read
only once cannot be checked. Pass `deterministic=True` if you know that its samples have
no random augmentation.

### Describe the samples with a schema

A sample is a dict with the schema's columns. It can also be a tuple, if you name its
entries with `names=`. Choose a type for each column.

| Your value | Schema type | How it is stored |
|---|---|---|
| Array | [`writer.Tensor`][forebay.writer.Tensor] | As an array |
| Image | [`writer.Image`][forebay.writer.Image] | As PNG, which is lossless, unless you choose another codec |
| Clip of `uint8` RGB frames, `(T, H, W, 3)` | [`writer.Video`][forebay.writer.Video] | As H.264, encoded with x264 in the `ffmpeg` program or with NVENC on the GPU |
| Waveform, `int16` or `float32` | [`writer.Audio`][forebay.writer.Audio] | As FLAC |
| Bytes | [`writer.Blob`][forebay.writer.Blob] | As they are |
| List | [`writer.List`][forebay.writer.List] | As a list |
| Number | A NumPy number type | As that type |
| String | [`writer.Category`][forebay.writer.Category], [`writer.Text`][forebay.writer.Text] or `str` | As a string |

Two kinds of data have layouts of their own.

- **Volumes.** An `image` column of [`writer.Volume()`][forebay.writer.Volume] and a
  `label` column of `writer.Volume(label=True)` write a dataset for
  [`forebay.Patches`][forebay.Patches].
- **Tokens.** A [`writer.Tokens()`][forebay.writer.Tokens] column writes each sample as
  one document of Megatron shards, for [`forebay.Tokens`][forebay.Tokens]. You can add a
  [`writer.LossMask()`][forebay.writer.LossMask].

You can change the format later, for example to store smaller images or JPEGs.
[Priming](../concepts/priming.md) does that.

### Use several processes

Pass `workers=` to read the samples in several processes. They run through torch's
`DataLoader`, and the samples stay in order.

## Run your function on each sample { #per-sample-python }

Use [`forebay.Python(fn)`][forebay.Python] for a decoder or an augmentation library that
works on one sample at a time. Forebay reads the bytes and calls your function on its
worker threads. The function gets the blob columns of the sample, without a copy, and the
draw key as `sample["draw"]`.

Some libraries keep a random generator inside an object. An Albumentations `Compose` is
one. Set its seed from the draw key for every sample, and give each thread an object of
its own. `worker_init` does the second part. It builds one object per thread and passes it
to `fn`, like `worker_init_fn` in a torch `DataLoader`.

```python
--8<-- "snippets/custom_albumentations.py"
```

```text
(8, 32, 32, 3) uint8 the same with 1 and 8 threads: True
```

The number of threads does not change the result, because each sample's draws depend only
on its key.

Other libraries draw from the global generators of the process. torchvision's random
transforms and `numpy.random` do. Call them inside
`forebay.random.Random(sample["draw"]).seeded()`, which sets the global seeds for one
sample at a time, under a lock. [Randomness](../concepts/randomness.md#other-libraries)
has a table of what to do for each kind of library.

[Custom kernels and .map](kernels.md#forebaypython-your-function-on-each-sample) describes
everything the function receives.

## Work on whole batches of bytes { #whole-batches-of-bytes }

Use [`forebay.Bytes(column)`][forebay.Bytes] if your decoder takes a whole batch, or hands
the data to a GPU kernel. It delivers `batch[column]` as a list of `bytes`, and a
[`.map`](kernels.md#map-your-function-on-the-batch) turns that into what you need. You can
put `Image` and `Tensor` sources beside it. They deliver the same samples.

```python
--8<-- "snippets/custom_raw_bytes.py"
```

```text
[14.0, 7.0, 11.0, 9.0] [3, 2, 3, 1]
```

In a `.map`, draw random numbers from `forebay.random.Random(batch["draw"])`. It gives one
row of draws per sample.

## Add a native decoder { #a-native-decoder }

If a format is common and converting it takes too long, decode it in Rust. Forebay then
plans the reads, and no Python runs per sample.

- **Each row decodes by itself, on the CPU.** You only need a decoder. [Custom
  formats](custom-formats.md) builds one for point clouds.
- **Anything more**, such as GPU decoding or joining other sources. Start from
  [Design](../concepts/design.md) and from the crates of the existing formats:
  `crates/forebay-image`, `crates/forebay-video`, `crates/forebay-tensor`,
  `crates/forebay-tokens`, `crates/forebay-audio` and `crates/forebay-boxes` (boxes of
  volumes and windows of arrays).

Open an issue first, so that we can agree on the design.
