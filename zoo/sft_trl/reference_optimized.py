"""TRL's packed SFT batches as fast as torch makes them: the trainer's packed dataset read straight from its Arrow
buffers, each batch concatenated with NumPy (no per-id Python lists, no worker processes) and finished on the GPU."""
import numpy as np
import torch


def _flat(dataset, column):
    """(values, offsets) of a list column over all rows."""
    import pyarrow as pa

    c = dataset.data.column(column).combine_chunks()
    c = c.chunk(0) if isinstance(c, pa.ChunkedArray) else c
    return c.values.to_numpy(zero_copy_only=False), c.offsets.to_numpy()


class Packed:
    """`packed`: SFTTrainer.train_dataset; `batch(rows)` is what its padding-free collator makes of those rows."""

    def __init__(self, packed):
        packed = packed.flatten_indices() if packed._indices is not None else packed
        self.columns = {k: _flat(packed, k) for k in ("input_ids", "labels", "seq_lengths")}
        self.rows = len(packed)

    def gather(self, column, rows):
        values, at = self.columns[column]
        return np.concatenate([values[at[r]:at[r + 1]] for r in rows])

    def batch(self, rows):
        n = self.gather("seq_lengths", rows)  # (the records' lengths)
        ends = np.cumsum(n)
        cu = np.concatenate([[0], ends, np.repeat(ends[-1:], -(len(n) + 1) % 16)])  # (a multiple of 16)
        host = np.empty((4, int(ends[-1])), np.int32)
        host[0], host[1] = self.gather("input_ids", rows), self.gather("labels", rows)
        host[2] = np.arange(host.shape[1]) - np.repeat(ends - n, n)
        host[3] = np.repeat(np.arange(len(n)), n)
        x = torch.from_numpy(host).pin_memory().cuda(non_blocking=True)
        cu = torch.from_numpy(cu.astype(np.int32)).pin_memory().cuda(non_blocking=True)
        position, longest = x[2:3].long(), int(n.max())
        return {"input_ids": x[0:1].long(), "labels": x[1:2].long().masked_fill(position == 0, -100),
                "position_ids": position, "cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": longest,
                "max_length_k": longest, "seq_idx": x[3:4]}


def loader(packed, batch):
    p = Packed(packed)
    while True:
        order = torch.randperm(p.rows).numpy()
        for i in range(0, len(order), batch):
            yield p.batch(order[i:i + batch])
