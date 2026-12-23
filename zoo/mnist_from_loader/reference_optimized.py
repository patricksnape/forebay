"""MNIST as fast as torch makes it: torchvision parses the files once, the whole split (47 MB) sits on the GPU, and a
batch is one index and one normalisation there, over a fresh permutation per epoch."""
import torch
from reference import dataset


def loader(root, batch):
    ds = dataset(root, transform=None)
    images, labels = ds.data[:, None].cuda(), ds.targets.cuda()
    while True:
        order = torch.randperm(len(images), device="cuda")
        for i in range(0, len(order) - batch + 1, batch):
            pick = order[i:i + batch]
            yield images[pick].float().div_(255).sub_(0.1307).div_(0.3081), labels[pick]
