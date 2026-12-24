# Pretrain a language model with nanoGPT batches { #language-model-pretraining-nanogpts-batches }

nanoGPT stores its training text as one long file of token IDs, `train.bin`. Each sample
is a slice of that file, and the target is the same slice moved along by one ID. This
example reads the same file and gives the same `x` and `y`.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` is the `get_batch` function of
[nanoGPT](https://github.com/karpathy/nanoGPT). `train.bin` holds GPT-2 IDs as `uint16` in
one stream, with the end-of-text ID after every document. For each batch, the training
thread

1. opens a new `np.memmap` of the file;
2. draws `batch_size` offsets uniformly, with replacement;
3. stacks `block_size + 1` IDs from each offset, as `int64` inputs and targets;
4. copies them to the GPU from pinned memory.

## The Forebay pipeline

```python
--8<-- "zoo/lm_nanogpt/forebay_loader.py"
```

[`forebay.index.tokens`][forebay.index.tokens] indexes `train.bin` where it is.
`Plan(units=forebay.TokenWindows(block_size))` cuts the stream into windows of
`block_size + 1` IDs, and [`forebay.Tokens`][forebay.Tokens] delivers them. The inputs and
targets are views of one `int64` batch on the GPU.

Windows start at multiples of `block_size`, and each epoch reads every window once. You
can choose how they are shuffled.

| Order | What it does |
|---|---|
| `Shuffle.GLOBAL` | Shuffles all windows afresh each epoch. |
| [`Blocks`][forebay.Blocks], with `blocks=True` | Reads 1 MiB at a time and shuffles the windows of 64 such blocks together. The reads are larger. |

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/lm_nanogpt/check.py OUT` runs the check on TinyStories.
`zoo/lm_nanogpt/prepare.py` tokenizes it with GPT-2 into 541,469,600 IDs.

| | nanoGPT | Forebay |
|---|---|---|
| encoding | `tiktoken` GPT-2 | `train.bin` equals it for the first 500 stories |
| windows | `data[i:i+1024]`, `data[i+1:i+1025]` | every window equals nanoGPT's `x` and `y` at its offset |
| batches | int64 `(12, 1024)` | the same shape and dtype |
| where windows start | uniform offsets | the same spread over 100 parts of the corpus (TV 0.023, noise bound 0.054) |
| an epoch | draws with replacement cover 63% of the windows | every window once |

TV is the total variation distance between two distributions. It is 0 when they are
identical. The noise bound is what random sampling alone would give.

Look at the last row. Drawing with replacement repeats some windows and misses others, so
nanoGPT covers 63% of the windows with as many draws as Forebay makes in an epoch.

## Throughput

The workload is batches of 12 x 1,024 IDs, delivered to the GPU. The machine had a Ryzen 5
3600 and an RTX 2060 SUPER, and the data was in the page cache. To reproduce, run
`python zoo/lm_nanogpt/bench.py OUT`.

| nanoGPT `get_batch` | Forebay as-is (`Shuffle.GLOBAL`) | Forebay `Blocks` |
|---|---|---|
| 24,528/s | 63,924/s (x2.6) | 48,162/s (x2.0) |

For a corpus that does not fit in memory, [Language
models](../guides/language-models.md#performance) compares the loaders with a cold cache.

## Caveats

nanoGPT can start a window at any offset. Forebay's windows start at multiples of
`block_size`.

## Upstream
[karpathy/nanoGPT](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291) at commit `3adf61e154c3fe3fca428ad6bc3818b27a3b8291` (commit of 2025-11-12, the current head; no releases).

- The "upstream default" row runs `get_batch`, copied, with its globals as arguments.
- Upstream's own machine settings: no workers (the training process makes each batch). The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| `get_batch` | [`train.py`, line 116](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L116-L131) |
| batch and block size | [`train.py`, line 49](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L49-L50) |

Our loader does not differ from upstream's in anything but the tuned settings.
