# Language-model pretraining: nanoGPT's `get_batch` on TinyStories

Canonical: [nanoGPT](https://github.com/karpathy/nanoGPT)'s data loading (`reference.py`: `train.py`'s
`get_batch`, verbatim, with its globals as arguments). nanoGPT trains on `train.bin`, GPT-2 ids as uint16 in one
stream (`data/openwebtext/prepare.py`: `tiktoken`'s `encode_ordinary`, then the end-of-text id after every
document). Each batch draws `batch_size` offsets uniformly, with replacement, from a fresh `np.memmap`, stacks
`block_size + 1` ids from each as int64 inputs and targets, and copies them to the GPU from pinned memory on the
training thread.

forebay: the same `train.bin`, read in place (`forebay.index.tokens`), and `forebay.Plan(units=forebay.TokenWindows(1024))` with
`forebay.Tokens()`.
Windows start at multiples of `block_size`, and every epoch reads each one once in a fresh order
(`Shuffle.GLOBAL`), or shuffles them within 1 MiB blocks (`Blocks`). The inputs and targets are views of one int64
batch on the GPU.

Data: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (`TinyStoriesV2-GPT4-train.txt` and
`-valid.txt`, CDLA-Sharing-1.0) and GPT-2's `tokenizer.json`
([openai-community/gpt2](https://huggingface.co/openai-community/gpt2)). `python zoo/lm_nanogpt/prepare.py
TINYSTORIES_DIR OUT` tokenizes the 2,717,700 stories into 541,469,600 ids with `forebay.ingest.tokenize`, as
nanoGPT's `prepare.py` would, and writes a Megatron shard whose `.bin` is nanoGPT's `train.bin` (`OUT/train.bin`
links to it). `zoo/lm_megatron` reads the same shard.

Check (`python zoo/lm_nanogpt/check.py OUT`):

| | nanoGPT | forebay |
|---|---|---|
| encoding | `tiktoken` GPT-2 | `train.bin` equals it for the first 500 stories (100,167 ids) |
| windows | `data[i:i+1024]`, `data[i+1:i+1025]` | every window equals nanoGPT's `x` and `y` at its offset (2,400 windows) |
| batches | int64 `(12, 1024)` | the same shape and dtype |
| where windows start | uniform offsets | the same spread over 100 parts of the corpus (TV 0.023, noise bound 0.054) |
| an epoch | draws with replacement cover 63% of the windows | every window once |

Throughput (`python zoo/lm_nanogpt/bench.py OUT`), B 12 x 1024 to the GPU, warm (Ryzen 5 3600, RTX 2060 SUPER):

| nanoGPT `get_batch` | forebay as-is (`Shuffle.GLOBAL`) | forebay `Blocks` |
|---|---|---|
| 24,528/s | 63,924/s (x2.6) | 48,162/s (x2.0) |

Gaps found:

- forebay delivered int32 ids, which PyTorch's `cross_entropy` refuses as targets: `Pipeline.tokens` now delivers
  int64 by default (`dtype=forebay.DType.INT32` for half the bytes).
- Not done, by design: nanoGPT starts windows at any offset; forebay's start at multiples of `block_size`, and
  each is read once per epoch.

## Upstream
[karpathy/nanoGPT](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291) at commit `3adf61e154c3fe3fca428ad6bc3818b27a3b8291` (commit of 2025-11-12, the current head; no releases).

- The "upstream default" row runs `get_batch`, copied, with its globals as arguments.
- Upstream's own machine settings: no workers (the training process makes each batch). The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| `get_batch` | [`train.py`, line 116](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L116-L131) |
| batch and block size | [`train.py`, line 49](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py#L49-L50) |

Our loader does not differ from upstream's in anything but the tuned settings.
