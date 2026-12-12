"""The token-loader benchmark corpus: synthetic uint16 ids in Megatron's format, converted for each loader.

    python bench/tokens/corpus.py OUT [--tokens 2147483648] [--seq 2048] [--median 600] [--forebay-only]

Writes, under OUT:

- `megatron/corpus.bin` + `.idx`: the ids as one Megatron shard (index version 1), documents of log-normal
  length (median about 600 ids, each ending in id 0). The `.bin` is also nanoGPT's `train.bin` (raw uint16).
- `litdata/`: the same stream for LitData's `TokensLoader` (`litdata.optimize`, 64 MB chunks).
- `mds/`: Mosaic Streaming MDS shards of consecutive `seq + 1`-id samples (as llm-foundry's `concat_tokens`
  conversion cuts them), in a `tokens` bytes column.
- `megatron/_forebay/`: forebay's manifest of the shard (`forebay.index.tokens`), which forebay reads in place.

`--median` sets the documents' median length and `--forebay-only` writes just the Megatron shard and forebay's
manifest: a small corpus of short documents (`--tokens 12000000 --median 300`, about 25k documents) is the packing
benchmark's.

The ids are uniform over a 50,257-id vocabulary from `numpy.random.default_rng(0)`: loaders read bytes, so the
values do not matter, only the sizes. Every loader reads the same tokens.
"""

from __future__ import annotations

import argparse
import os
import struct
import time

import numpy as np

VOCAB = 50257
BLOCK = 1 << 24  # ids generated at once


def megatron(out: str, tokens: int, median: int = 600) -> np.ndarray:
    """Write the Megatron shard; return the documents' lengths."""
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    lens: list[np.ndarray] = []
    total = 0
    while total < tokens:
        ls = np.maximum(
            rng.lognormal(np.log(median), 1.0, size=1 << 16).astype(np.int64), 2
        )
        lens.append(ls)
        total += int(ls.sum())
    doc = np.concatenate(lens)
    cut = int(np.searchsorted(np.cumsum(doc), tokens))
    doc = doc[: cut + 1]
    doc[-1] -= int(doc.sum()) - tokens
    doc = doc[doc > 0]
    ends = np.cumsum(doc)
    with open(os.path.join(out, "corpus.bin"), "wb") as f:
        for a in range(0, tokens, BLOCK):
            n = min(BLOCK, tokens - a)
            ids = rng.integers(1, VOCAB, size=n, dtype=np.uint16)
            # (each document's last id is the end-of-document id 0)
            lo, hi = np.searchsorted(ends, a + 1), np.searchsorted(ends, a + n)
            last = ends[lo : hi + 1] - 1 - a
            ids[last[(last >= 0) & (last < n)]] = 0
            f.write(ids.tobytes())
    n = len(doc)
    with open(os.path.join(out, "corpus.idx"), "wb") as f:
        f.write(
            b"MMIDIDX\x00\x00"
            + struct.pack("<Q", 1)
            + bytes([8])
            + struct.pack("<QQ", n, n + 1)
        )
        f.write(doc.astype(np.int32).tobytes())
        f.write((np.concatenate([[0], ends[:-1]]) * 2).astype(np.int64).tobytes())
        f.write(np.arange(n + 1, dtype=np.int64).tobytes())
    return doc


PIECE = 1 << 20  # ids per LitData item (TokensLoader concatenates them)


def _litdata_item(arg: tuple[str, int]) -> object:
    """Item `k` of the stream (a top-level function: litdata spawns its workers)."""
    import torch

    src, k = arg
    ids = np.memmap(src, np.uint16, "r")
    return torch.from_numpy(np.array(ids[k * PIECE : (k + 1) * PIECE]))


def litdata_dir(src: str, out: str) -> None:
    """The stream as LitData token chunks."""
    import litdata

    n = -(-(os.path.getsize(src) // 2) // PIECE)
    litdata.optimize(
        fn=_litdata_item,
        inputs=[(src, k) for k in range(n)],
        output_dir=out,
        chunk_bytes="64MB",
        item_loader=litdata.streaming.item_loader.TokensLoader(),
        num_workers=4,
    )


def mds_dir(src: str, out: str, seq: int) -> None:
    """The stream as MDS samples of `seq + 1` consecutive ids."""
    from streaming import MDSWriter

    ids = np.memmap(src, np.uint16, "r")
    n = len(ids) // (seq + 1)
    with MDSWriter(out=out, columns={"tokens": "bytes"}, size_limit="64mb") as w:
        for k in range(n):
            w.write({"tokens": ids[k * (seq + 1) : (k + 1) * (seq + 1)].tobytes()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=1 << 31)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--median", type=int, default=600)
    ap.add_argument("--forebay-only", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    t = time.time()
    doc = megatron(os.path.join(out, "megatron"), a.tokens, a.median)
    print(
        f"megatron: {a.tokens} ids, {len(doc)} documents (median {int(np.median(doc))}) in {time.time() - t:.0f} s"
    )
    src = os.path.join(out, "megatron", "corpus.bin")
    if not a.forebay_only:
        t = time.time()
        litdata_dir(src, os.path.join(out, "litdata"))
        print(f"litdata in {time.time() - t:.0f} s")
        t = time.time()
        mds_dir(src, os.path.join(out, "mds"), a.seq)
        print(f"mds in {time.time() - t:.0f} s")
    import forebay

    t = time.time()
    forebay.index.tokens(os.path.join(out, "megatron"), src)
    print(f"forebay index in {time.time() - t:.1f} s")


if __name__ == "__main__":
    main()
