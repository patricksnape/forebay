"""nanoGPT's data loading (github.com/karpathy/nanoGPT, train.py, `get_batch`): verbatim, its globals as arguments
and a `generator` added so that the check can repeat a run.

nanoGPT trains on `train.bin`: GPT-2 ids (`tiktoken.get_encoding("gpt2").encode_ordinary`, then `eot_token`
after every document, data/openwebtext/prepare.py), uint16, one stream. Each batch draws `batch_size` offsets
uniformly with replacement and takes `block_size + 1` consecutive ids from each: inputs `x` and targets `y`
shifted by one.

Upstream (README.md links each line, and says where this differs):
https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291
"""

import os

import numpy as np
import torch


def get_batch(data_dir: str, split: str, batch_size: int, block_size: int, device: str = "cuda",
              generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """train.py `get_batch(split)`: `data_dir`, `batch_size`, `block_size` and `device` are its globals."""
    # We recreate np.memmap every batch to avoid a memory leak, as per
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    name = "train.bin" if split == "train" else "val.bin"
    data = np.memmap(os.path.join(data_dir, name), dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([torch.from_numpy((data[i:i + block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i + 1:i + 1 + block_size]).astype(np.int64)) for i in ix])
    if device.startswith("cuda"):
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y
