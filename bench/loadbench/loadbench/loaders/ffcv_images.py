"""FFCV image loader as ffcv-imagenet's train_imagenet.py builds it (normalisation left out: the
contract is uint8 on the GPU)."""
import itertools


def ffcv(beton: str, batch: int = 256, workers: int = 10, in_memory: bool = True, res: int = 224):
    import torch
    from ffcv.fields.basics import IntDecoder
    from ffcv.fields.rgb_image import RandomResizedCropRGBImageDecoder
    from ffcv.loader import Loader, OrderOption
    from ffcv.transforms import RandomHorizontalFlip, Squeeze, ToDevice, ToTensor, ToTorchImage

    dev = torch.device("cuda:0")
    order = OrderOption.RANDOM if in_memory else OrderOption.QUASI_RANDOM
    loader = Loader(beton, batch_size=batch, num_workers=workers, order=order, os_cache=in_memory,
                    drop_last=True,
                    pipelines={"image": [RandomResizedCropRGBImageDecoder((res, res)), RandomHorizontalFlip(),
                                         ToTensor(), ToDevice(dev, non_blocking=True), ToTorchImage()],
                               "label": [IntDecoder(), ToTensor(), Squeeze(), ToDevice(dev, non_blocking=True)]})
    for e in itertools.count():
        yield from loader
