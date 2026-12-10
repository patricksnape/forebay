"""SPDL (Meta) image loader as its ImageNet examples build one: decoding on a thread pool with FFmpeg, the random
resized crop and flip as an FFmpeg filter per image (its parameters drawn as torchvision draws them), batches
assembled in pinned memory and moved to the GPU. The same contract as the other image loaders."""
import math
import os
import random


def _files(root: str):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    return [(os.path.join(root, c, f), i) for i, c in enumerate(classes)
            for f in sorted(os.listdir(os.path.join(root, c)))]


def _rrc(w: int, h: int, rng: random.Random, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)):
    """torchvision's RandomResizedCrop parameters: (crop w, crop h, x, y)."""
    area = w * h
    for _ in range(10):
        a = area * rng.uniform(*scale)
        r = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        cw, ch = int(round(math.sqrt(a * r))), int(round(math.sqrt(a / r)))
        if 0 < cw <= w and 0 < ch <= h:
            return cw, ch, rng.randint(0, w - cw), rng.randint(0, h - ch)
    s = min(w, h)
    return s, s, (w - s) // 2, (h - s) // 2


def spdl(root: str, batch: int = 256, threads: int = 10, seed: int = 0):
    import spdl.io
    import torch
    from spdl.pipeline import PipelineBuilder

    files = _files(root)
    cuda = spdl.io.cuda_config(device_index=0)

    def source():
        rng = random.Random(seed)
        while True:
            order = files[:]
            rng.shuffle(order)
            yield from order

    rngs: dict[int, random.Random] = {}

    def decode(item):
        path, label = item
        rng = rngs.setdefault(threading_id(), random.Random(seed ^ threading_id()))
        packets = spdl.io.demux_image(path)
        cw, ch, x, y = _rrc(packets.width, packets.height, rng)
        flt = f"crop={cw}:{ch}:{x}:{y},scale=224:224" + (",hflip" if rng.random() < 0.5 else "") + ",format=rgb24"
        return spdl.io.decode_packets(packets, filter_desc=flt), label

    def collate(items):
        frames, labels = zip(*items)
        buf = spdl.io.convert_frames(list(frames))  # (pinned host memory: [B, H, W, C] uint8)
        x = spdl.io.to_torch(spdl.io.transfer_buffer(buf, device_config=cuda)).permute(0, 3, 1, 2)
        return x, torch.tensor(labels, device="cuda:0")

    pipe = (PipelineBuilder().add_source(source()).pipe(decode, concurrency=threads).aggregate(batch)
            .pipe(collate).add_sink(4).build(num_threads=threads))
    with pipe.auto_stop():
        yield from pipe


def threading_id() -> int:
    import threading

    return threading.get_ident()
