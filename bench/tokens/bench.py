"""Token loaders compared: windows of `seq + 1` ids per second, as a language-model training loop takes them.

    python bench/tokens/bench.py CORPUS LOADER [--seconds 20] [--batch 32] [--seq 2048] [--workers 6]

CORPUS is `bench/tokens/corpus.py`'s output directory. LOADER is one of:

- `memmap`: nanoGPT's `get_batch` (random offsets into a `np.memmap` of the `.bin`, re-opened every batch).
- `megatron`: Megatron-Core's `GPTDataset` over the `.bin` / `.idx` (its document, sample and shuffle indexes),
  in a torch `DataLoader` with `--workers` workers, as Megatron-LM trains. Each sample is its `tokens` and
  `labels` (the window's `seq + 1` ids, as inputs and targets), `loss_mask` and `position_ids`, without the
  dense attention mask (`--no-create-attention-mask-in-dataloader`, as flash-attention training runs).
- `litdata`: LitData's `StreamingDataset` with `TokensLoader(block_size=seq + 1)`, shuffled, in its
  `StreamingDataLoader` with `--workers` workers.
- `mosaic`: Mosaic Streaming's `StreamingDataset` over the MDS samples, shuffled, in a torch `DataLoader` with
  `--workers` workers, each sample decoded from bytes as llm-foundry's text dataset does.
- `forebay-global`, `forebay-blocks`: `Pipeline.tokens` with `Shuffle.GLOBAL` (a read per window) and
  `Blocks(1 MiB of ids, 64)` (1 MiB reads), on the CPU.
- `forebay-global-docs`, `forebay-blocks-docs`: the same with `document_order=DocumentOrder.SHUFFLED` (each
  epoch shuffles the documents before cutting windows, as Megatron does: a read per document piece).
- `forebay-global-packed`, `forebay-blocks-packed`: `Pipeline.tokens` with `DocumentPacking()` (whole documents
  packed into each sample) under `Shuffle.GLOBAL` (a read per document) and `Blocks(64, 64)` (64 documents per
  read); for a corpus of short documents (`corpus.py --forebay-only --tokens 12000000 --median 300`) with `--seq 1023`.

Every loader delivers host arrays or tensors of `batch` windows. Time to the first batch (which includes building
indexes) is reported apart; the rate is taken over `--seconds` after 10 warm-up batches. Run cold under
`bench/cold.py` with `--evict CORPUS`.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np


def memmap(corpus: str, batch: int, seq: int, workers: int) -> Iterator[Any]:
    path = os.path.join(corpus, "megatron", "corpus.bin")
    n = os.path.getsize(path) // 2
    rng = np.random.default_rng(0)
    while True:
        # (nanoGPT's get_batch: a fresh memmap per batch, to avoid its memory leak)
        data = np.memmap(path, dtype=np.uint16, mode="r")
        ix = rng.integers(0, n - seq - 1, size=batch)
        yield np.stack([data[i : i + seq + 1].astype(np.int64) for i in ix])


def megatron(corpus: str, batch: int, seq: int, workers: int) -> Iterator[Any]:
    import torch
    from megatron.core.datasets.blended_megatron_dataset_builder import (
        BlendedMegatronDatasetBuilder,
    )
    from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig

    class Tokenizer:
        eod, pad, bos, unique_identifiers = 0, 0, None, {"class": "bench"}
        vocab_size = 50257

    prefix = os.path.join(corpus, "megatron", "corpus")
    config = GPTDatasetConfig(
        random_seed=0,
        sequence_length=seq,
        blend=([prefix], None),
        split="100,0,0",
        tokenizer=Tokenizer(),
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        path_to_cache=os.path.join(corpus, "megatron-cache"),
        mmap_bin_files=True,
        create_attention_mask=False,
    )
    samples = (os.path.getsize(prefix + ".bin") // 2) // seq
    train = BlendedMegatronDatasetBuilder(
        GPTDataset, [samples, None, None], lambda: True, config
    ).build()[0]
    loader = torch.utils.data.DataLoader(
        train,
        batch_size=batch,
        num_workers=workers,
        shuffle=False,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers else None,
    )
    while True:
        for b in loader:
            yield b["tokens"]


def litdata(corpus: str, batch: int, seq: int, workers: int) -> Iterator[Any]:
    from litdata import StreamingDataLoader, StreamingDataset, TokensLoader

    ds = StreamingDataset(
        os.path.join(corpus, "litdata"),
        item_loader=TokensLoader(block_size=seq + 1),
        shuffle=True,
        seed=0,
    )
    loader = StreamingDataLoader(ds, batch_size=batch, num_workers=workers)
    while True:
        yield from loader


def mosaic(corpus: str, batch: int, seq: int, workers: int) -> Iterator[Any]:
    import torch
    from streaming import StreamingDataset

    class Text(StreamingDataset):
        def __getitem__(
            self, i: int
        ) -> Any:  # (llm-foundry's StreamingTextDataset reads its tokens column so)
            return torch.from_numpy(
                np.frombuffer(super().__getitem__(i)["tokens"], np.uint16).astype(
                    np.int64
                )
            )

    ds = Text(
        local=os.path.join(corpus, "mds"),
        shuffle=True,
        shuffle_seed=0,
        batch_size=batch,
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch, num_workers=workers, persistent_workers=workers > 0
    )
    while True:
        yield from loader


def _forebay(
    shuffle: Any, corpus: str, batch: int, seq: int, packed: bool = False, docs: bool = False
) -> Iterator[Any]:
    import forebay

    plan = forebay.Plan(
        forebay.Dataset(os.path.join(corpus, "megatron")),
        global_batch_size=batch,
        seed=0,
        shuffle=shuffle,
        units=forebay.TokenWindows(
            seq,
            packing=forebay.DocumentPacking() if packed else None,
            order=forebay.DocumentOrder.SHUFFLED if docs else forebay.DocumentOrder.STORAGE,
        ),
    )
    pipe = forebay.Pipeline(plan, forebay.Tokens()).to_numpy()
    for _, b in pipe.steps():
        yield b["tokens"]


def forebay_global(corpus: str, batch: int, seq: int, workers: int) -> Iterator[Any]:
    import forebay

    yield from _forebay(forebay.Shuffle.GLOBAL, corpus, batch, seq)


def forebay_blocks(corpus: str, batch: int, seq: int, workers: int) -> Iterator[Any]:
    import forebay

    yield from _forebay(
        forebay.Blocks((1 << 20) // ((seq + 1) * 2), 64), corpus, batch, seq
    )


def forebay_global_docs(corpus: str, batch: int, seq: int, workers: int) -> Iterator[Any]:
    import forebay

    yield from _forebay(forebay.Shuffle.GLOBAL, corpus, batch, seq, docs=True)


def forebay_blocks_docs(corpus: str, batch: int, seq: int, workers: int) -> Iterator[Any]:
    import forebay

    yield from _forebay(
        forebay.Blocks((1 << 20) // ((seq + 1) * 2), 64), corpus, batch, seq, docs=True
    )


def forebay_global_packed(corpus: str, batch: int, seq: int, workers: int) -> Iterator[Any]:
    import forebay

    yield from _forebay(forebay.Shuffle.GLOBAL, corpus, batch, seq, packed=True)


def forebay_blocks_packed(corpus: str, batch: int, seq: int, workers: int) -> Iterator[Any]:
    import forebay

    yield from _forebay(forebay.Blocks(64, 64), corpus, batch, seq, packed=True)


LOADERS = {
    "memmap": memmap,
    "megatron": megatron,
    "litdata": litdata,
    "mosaic": mosaic,
    "forebay-global": forebay_global,
    "forebay-blocks": forebay_blocks,
    "forebay-global-docs": forebay_global_docs,
    "forebay-blocks-docs": forebay_blocks_docs,
    "forebay-global-packed": forebay_global_packed,
    "forebay-blocks-packed": forebay_blocks_packed,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus")
    ap.add_argument("loader", choices=LOADERS)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    it = LOADERS[a.loader](os.path.abspath(a.corpus), a.batch, a.seq, a.workers)
    b = next(it)
    first = time.perf_counter() - t0
    # (Megatron's `tokens` are the inputs: its `labels` carry the last id)
    assert b.shape[0] == a.batch and b.shape[1] in (a.seq, a.seq + 1), b.shape
    for _ in range(10):
        next(it)
    t, n = time.perf_counter(), 0
    while time.perf_counter() - t < a.seconds:
        next(it)
        n += 1
    dt = time.perf_counter() - t
    w = n * a.batch / dt
    print(
        f"{a.loader}: first batch {first:.1f} s; {w:,.0f} windows/s = {w * a.seq / 1e6:.1f}M tokens/s over {dt:.0f} s"
    )


if __name__ == "__main__":
    main()
