"""nanoGPT's batches as fast as torch makes them: one memory map, the batch's windows gathered in one indexing
operation as uint16, widened and shifted on the GPU, two batches kept ready by a thread. The same windows as
`get_batch` for the same generator."""
import os
import queue
import threading

import numpy as np
import torch


def loader(data_dir, batch, block, generator=None, ahead=2):
    data = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
    span, ready, stop = np.arange(block + 1), queue.Queue(ahead), threading.Event()

    def read():
        while not stop.is_set():
            at = torch.randint(len(data) - block, (batch,), generator=generator).numpy()
            ready.put(torch.from_numpy(data[at[:, None] + span]).pin_memory())

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    try:
        while True:
            ids = ready.get().cuda(non_blocking=True).long()
            yield ids[:, :-1], ids[:, 1:]
    finally:
        stop.set()
        while thread.is_alive():  # (free the slot it may be waiting for)
            try:
                ready.get(timeout=0.1)
            except queue.Empty:
                pass
