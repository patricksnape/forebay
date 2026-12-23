"""P x K batches as fast as torch and torchvision make them: ImageFolder over torchvision's own JPEG reader and v2
transforms on uint8 tensors, normalised on the GPU; the same sampler and the same augmentation draws."""
import torch


def read_rgb(path):
    from torchvision.io import ImageReadMode, decode_jpeg, read_file

    return decode_jpeg(read_file(path), mode=ImageReadMode.RGB)


def transform():
    from torchvision.transforms import v2

    return v2.Compose([v2.RandomResizedCrop(224, antialias=True), v2.RandomHorizontalFlip()])


def loader(folder, sampler_for, mean, std, workers, prefetch):
    """`sampler_for(labels)`: the batch sampler."""
    from torchvision.datasets import ImageFolder

    ds = ImageFolder(folder, transform(), loader=read_rgb)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler_for(ds.targets), num_workers=workers, pin_memory=True,
                                     prefetch_factor=prefetch)
    m, s = (255 * torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in (mean, std))
    for x, y in dl:
        yield x.cuda(non_blocking=True).float().sub_(m).div_(s), y.cuda(non_blocking=True)
