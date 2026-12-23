"""OpenCLIP's webdataset input as fast as torch and torchvision make it: the same shards, shuffle and tokenizer, with
torchvision's JPEG reader and vectorised uint8 bicubic crop in place of Pillow's; the batch travels as uint8 and is
normalised on the GPU."""
import torch


def decode_crop(jpeg, crop):
    """open_clip's training crop (`crop`: its RandomResizedCrop) of JPEG bytes: uint8 [3, 224, 224]."""
    from torchvision.io import ImageReadMode, decode_jpeg
    from torchvision.transforms.v2.functional import resized_crop

    x = decode_jpeg(torch.frombuffer(bytearray(jpeg), dtype=torch.uint8), mode=ImageReadMode.RGB)
    x = x.permute(1, 2, 0).contiguous().permute(2, 0, 1)  # (torchvision's resize is fastest on this layout)
    box = crop.get_params(x, crop.scale, crop.ratio)
    return resized_crop(x, *box, list(crop.size), interpolation=crop.interpolation, antialias=True).contiguous()


def loader(urls, tokenizer, batch, workers, prefetch):
    import open_clip
    import webdataset as wds

    crop, *_, norm = open_clip.image_transform(224, is_train=True).transforms
    ds = (wds.WebDataset(urls, resampled=True, shardshuffle=False, empty_check=False).shuffle(1000)
          .rename(image="jpg", text="txt")
          .map_dict(image=lambda b: decode_crop(b, crop), text=lambda b: tokenizer([b.decode()])[0])
          .to_tuple("image", "text").batched(batch, partial=False))
    dl = wds.WebLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=prefetch, pin_memory=True)
    mean, std = (255 * torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in (norm.mean, norm.std))
    for x, t in dl:
        yield x.cuda(non_blocking=True).float().sub_(mean).div_(std), t.cuda(non_blocking=True)
