"""Megatron's GPT samples as fast as torch makes them: GPTDataset's own index and samples, read a batch at a time
(`__getitems__`) as the file's uint16 ids; the labels, loss mask and position ids are computed on the GPU, batched."""
import numpy as np
import torch


class Batches(torch.utils.data.Dataset):
    """`official`: reference.dataset(...)."""

    def __init__(self, official):
        self.official = official

    def __len__(self):
        return len(self.official)

    def __getitems__(self, rows):
        return torch.from_numpy(np.stack([self.official._query_document_sample_shuffle_indices(i)[0] for i in rows]))


def as_is(batch):
    return batch


def finish(ids, eod, pad):
    """GPTDataset.__getitem__ on [B, seq + 1] ids, with reset position ids and the end-of-document loss mask. `pad`:
    the dataset's own padding id."""
    ids = ids.long()
    tokens, labels = ids[:, :-1], ids[:, 1:]
    ends = tokens == eod
    at = torch.arange(tokens.shape[1], device=ids.device)
    start = torch.where(ends, at + 1, 0).cummax(1).values.roll(1, 1)  # (the first id after the last end before it)
    start[:, 0] = 0
    return {"tokens": torch.where(tokens == pad, 0, tokens), "labels": torch.where(labels == pad, 0, labels),
            "loss_mask": (~ends & (labels != pad)).float(), "position_ids": at - start}


def loader(official, batch, eod, workers, prefetch):
    dl = torch.utils.data.DataLoader(Batches(official), batch_size=batch, num_workers=workers, pin_memory=True,
                                     prefetch_factor=prefetch, persistent_workers=True, collate_fn=as_is)
    while True:
        for ids in dl:
            yield finish(ids.cuda(non_blocking=True), eod, official._pad_token_id)
