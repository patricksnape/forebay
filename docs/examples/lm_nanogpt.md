# Language-model pretraining: nanoGPT's batches

## What the canonical loader does
`reference.py` is [nanoGPT](https://github.com/karpathy/nanoGPT)'s `get_batch`. nanoGPT trains on `train.bin`:
GPT-2 ids as uint16 in one stream, with the end-of-text id after every document. Each batch opens a fresh
`np.memmap`, draws `batch_size` offsets uniformly with replacement, stacks `block_size + 1` ids from each as int64
inputs and targets, and copies them from pinned memory to the GPU on the training thread.

## The Forebay pipeline
```python
--8<-- "zoo/lm_nanogpt/forebay_loader.py"
```

- [`forebay.index.tokens`][forebay.index.tokens] reads nanoGPT's `train.bin` as it is, and
  `Plan(units=forebay.TokenWindows(block_size))` cuts windows of `block_size + 1` ids from it, and [`forebay.Tokens`][forebay.Tokens] delivers them.
- Windows start at multiples of `block_size`. Every epoch reads each window once in a fresh order
  (`Shuffle.GLOBAL`), or shuffles them within 1 MiB blocks ([`Blocks`][forebay.Blocks]) for larger reads.
- The inputs and targets are views of one int64 batch on the GPU.

## Checked against the canonical loader
`python zoo/lm_nanogpt/check.py OUT` runs the check on TinyStories tokenized with GPT-2 by `zoo/lm_nanogpt/prepare.py`
(541,469,600 ids).

| | nanoGPT | Forebay |
|---|---|---|
| encoding | `tiktoken` GPT-2 | `train.bin` equals it for the first 500 stories |
| windows | `data[i:i+1024]`, `data[i+1:i+1025]` | every window equals nanoGPT's `x` and `y` at its offset |
| batches | int64 `(12, 1024)` | the same shape and dtype |
| where windows start | uniform offsets | the same spread over 100 parts of the corpus (TV 0.023, noise bound 0.054) |
| an epoch | draws with replacement cover 63% of the windows | every window once |

## Throughput
Batches of 12 x 1024 ids to the GPU, the data in the page cache, on a Ryzen 5 3600 with an RTX 2060 SUPER. To
reproduce, run `python zoo/lm_nanogpt/bench.py OUT`.

| nanoGPT `get_batch` | Forebay as-is (`Shuffle.GLOBAL`) | Forebay `Blocks` |
|---|---|---|
| 24,528/s | 63,924/s (x2.6) | 48,162/s (x2.0) |

For a corpus that does not fit in memory, [Language models](../guides/language-models.md#performance) compares
the loaders cold.

## Caveats
nanoGPT starts windows at any offset. Forebay's windows start at multiples of `block_size`, and an epoch reads
each one once.

## Upstream
[karpathy/nanoGPT](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291) at commit `3adf61e154c3fe3fca428ad6bc3818b27a3b8291` (commit of 2025-11-12, the current head; no releases).

- The "upstream default" row runs `get_batch`, copied, with its globals as arguments.
- Upstream's own machine settings: no workers (the training process makes each batch). The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| `get_batch` | [`train.py`, line 116](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L116-L131) |
| batch and block size | [`train.py`, line 49](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L49-L50) |

Our loader does not differ from upstream's in anything but the tuned settings.
