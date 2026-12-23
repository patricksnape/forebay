"""OpenCLIP's webdataset pipeline, the parts that decide what a batch holds: shard list -> decode
-> rename(image=jpg, text=txt) -> tokenize (open_clip tokenizer) -> image transform
(open_clip.image_transform: train RandomResizedCrop(224, scale=(0.9, 1), bicubic) + Normalize; eval
Resize(224, bicubic) + CenterCrop) -> batched. Mirrors open_clip_train/data.py get_wds_dataset
(no shard resampling, single worker), with open_clip's own transforms and tokenizer.
https://github.com/mlfoundations/open_clip/blob/4cc208d3a44a2fb6d6435006a46f520d2ccc29b1/src/open_clip_train/data.py

Upstream (README.md links each line, and says where this differs):
https://github.com/mlfoundations/open_clip/tree/4cc208d3a44a2fb6d6435006a46f520d2ccc29b1
"""
import glob
import os

import open_clip
import webdataset as wds


def loader(root: str, batch: int, train: bool, model: str = "ViT-B-32"):
    urls = sorted(glob.glob(os.path.join(root, "*.tar")))
    pre = open_clip.image_transform(224, is_train=train)
    tok = open_clip.get_tokenizer(model)
    ds = (wds.WebDataset(urls, shardshuffle=False, empty_check=False).decode("pilrgb")
          .rename(image="jpg", text="txt", key="__key__").map_dict(image=pre, text=lambda t: tok([t])[0])
          .to_tuple("key", "image", "text").batched(batch, partial=True))
    return ds


def tokenizer(model: str = "ViT-B-32"):
    return open_clip.get_tokenizer(model)
