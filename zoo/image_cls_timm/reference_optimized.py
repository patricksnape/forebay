"""timm's training input as fast as torch and torchvision make it: timm's own loader, RandAugment, FastCollateMixup
and GPU PrefetchLoader, with the image work before them on uint8 tensors: torchvision's JPEG reader, and the crop
timm draws resized by torchvision's vectorised bicubic instead of Pillow's."""
import reference
import torch


def read_rgb(path):
    from torchvision.io import ImageReadMode, decode_jpeg, read_file

    return decode_jpeg(read_file(path), mode=ImageReadMode.RGB)


class TensorCrop:
    """timm's RandomResizedCropAndInterpolation on a uint8 tensor, returning a Pillow image for the ops after it."""

    def __init__(self, crop):
        self.crop = crop

    def __call__(self, x):
        from PIL import Image
        from torchvision.transforms.v2.functional import resized_crop

        c = self.crop
        box = c.get_params(x, c.scale, c.ratio)
        x = x.permute(1, 2, 0).contiguous().permute(2, 0, 1)  # (torchvision's resize is fastest on this layout)
        x = resized_crop(x, *box, list(c.size), interpolation=c.interpolation, antialias=True)
        return Image.fromarray(x.permute(1, 2, 0).contiguous().numpy())


def loader(folder, batch, workers, prefetch, num_classes):
    dl = reference.loader(folder, batch, workers, prefetch, num_classes)
    ds = dl.dataset
    ds.loader = read_rgb
    ds.transform.transforms[0] = TensorCrop(ds.transform.transforms[0])
    while True:
        yield from dl
