"""PyTorch's MNIST example (github.com/pytorch/examples, mnist/main.py): torchvision's MNIST dataset, which parses
the IDX files in Python, with `ToTensor()` and `Normalize((0.1307,), (0.3081,))`, in a shuffled DataLoader."""

import torch
from torchvision import datasets, transforms

TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])


def dataset(root: str, transform: object = TRANSFORM) -> datasets.MNIST:
    """The training split (`root` holds `MNIST/raw/`, as torchvision downloads it)."""
    return datasets.MNIST(root, train=True, download=False, transform=transform)


def loader(root: str, batch: int = 64, workers: int = 1) -> torch.utils.data.DataLoader:
    """main.py's train loader: batch 64, shuffled, `num_workers=1` and pinned memory on CUDA."""
    return torch.utils.data.DataLoader(dataset(root), batch_size=batch, shuffle=True, num_workers=workers,
                                       pin_memory=True, persistent_workers=workers > 0)
