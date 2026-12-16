# The torch recipe: an ImageFolder with RandomResizedCrop, a flip, ColorJitter
# and Normalize, read through a DataLoader.
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def main() -> None:
    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(64),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    ds = datasets.ImageFolder("data/images", transform=tf)
    loader = DataLoader(
        ds,
        batch_size=64,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(0),
    )

    print(len(ds), "samples,", len(loader), "steps per epoch;", ds.classes)
    for epoch in range(2):
        seen = []
        for x, y in loader:
            x = x.cuda(non_blocking=True)
            seen.append(y)
        print(
            "epoch",
            epoch,
            tuple(x.shape),
            x.dtype,
            x.device,
            "mean %.2f std %.2f" % (x.mean(), x.std()),
            "labels",
            torch.cat(seen).bincount().tolist(),
        )


# (the guard: DataLoader workers start by importing this module, under the
# forkserver and spawn start methods)
if __name__ == "__main__":
    main()
