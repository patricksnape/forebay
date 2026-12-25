"""The same batches from a faster torch loader. The conversations are tokenized once, with each image's grid and the
ids' positions; workers decode with torchvision, resize as uint8 and cut the patches as uint8; the GPU normalises them,
repeats them for the model's two frames and pads the ids."""
import torch
from torchvision.io import ImageReadMode, decode_image, read_file
from torchvision.transforms.v2 import functional as TF

import forebay_loader as L

SIDE, MERGE = 14, 2


def patches(path, grid):
    """One image's uint8 patches (n, 3, 14, 14), in the order the model merges them."""
    _, rows, cols = grid
    x = decode_image(read_file(path), ImageReadMode.RGB)
    x = TF.resize(x, [rows * SIDE, cols * SIDE], TF.InterpolationMode.BICUBIC, antialias=True)
    x = x.view(3, rows // MERGE, MERGE, SIDE, cols // MERGE, MERGE, SIDE)
    return x.permute(1, 4, 2, 5, 0, 3, 6).reshape(-1, 3, SIDE, SIDE)


class Conversations(torch.utils.data.Dataset):
    """Records of ids, loss mask, positions, image paths and grids (lists of tensors), an item each."""

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        return {**r, "patches": torch.cat([patches(p, g) for p, g in zip(r["paths"], r["image_grid_thw"].tolist())])}


def collate(rows):
    """End to end, as forebay's batches are: `forebay_loader.inputs` pads them on the GPU."""
    out = {k: torch.cat([r[k] for r in rows]) for k in ("input_ids", "loss_mask", "position_ids", "image_grid_thw",
                                                        "patches")}
    out["input_ids_offsets"] = torch.tensor([0] + [len(r["input_ids"]) for r in rows]).cumsum(0)
    return out


def loader(records, batch, workers, prefetch, pad_id, shuffle=True):
    dl = torch.utils.data.DataLoader(Conversations(records), batch_size=batch, shuffle=shuffle, collate_fn=collate,
                                     drop_last=True, num_workers=workers, pin_memory=True, persistent_workers=True,
                                     prefetch_factor=prefetch)
    while True:
        for b in dl:
            yield L.inputs({k: v.cuda(non_blocking=True) for k, v in b.items()}, pad_id)


def records(index, chat):
    """`prepare.py`'s conversations, read back from forebay's dataset, with their images' paths."""
    import json

    import forebay

    with open(chat) as f:
        paths = [json.loads(line)["images"] for line in f]
    names = ("input_ids", "loss_mask", "position_ids", "image_grid_thw")
    plan = forebay.Plan(forebay.Dataset(index), global_batch_size=64, shuffle=forebay.Shuffle.NONE,
                        last=forebay.Last.PARTIAL)
    out = []
    for _, b in forebay.Pipeline(plan, forebay.Fields(*names)).to_torch("cpu").epoch(0):
        ends = {k: b[forebay.keys.offsets_of(k)].tolist() for k in names}
        out += [{"paths": paths[row], **{k: b[k][ends[k][i]:ends[k][i + 1]].clone() for k in names}}
                for i, row in enumerate(b["row"].tolist())]
    return out
