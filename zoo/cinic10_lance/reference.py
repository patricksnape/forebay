"""The canonical loader: CINIC-10 image classification from lance-deeplearning-recipes.

Its `CustomImageDataset` and transforms, as written in
https://github.com/lancedb/lance-deeplearning-recipes/blob/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/image-classification/image-classification.ipynb.
Each item is one `take` from the Lance dataset, decoded with PIL and transformed by torchvision; a torch
DataLoader shuffles and batches them.

Upstream (README.md links each line, and says where this differs):
https://github.com/lancedb/lance-deeplearning-recipes/tree/27ddd608177205cc6f6fc9302f38b2d9df6dd56c
"""

import io

import lance
import torchvision.transforms as transforms
from PIL import Image
from torch.utils import data

CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)

transform_train = transforms.Compose(
    [
        transforms.Resize((32, 32)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)

transform_test = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Resize((32, 32)),
        transforms.Normalize(MEAN, STD),
    ]
)


class CustomImageDataset(data.Dataset):
    def __init__(self, classes, lance_dataset, transform=None):
        self.classes = classes
        self.ds = lance.dataset(lance_dataset)
        self.transform = transform

    def __len__(self):
        return self.ds.count_rows()

    def __getitem__(self, idx):
        raw_data = self.ds.take([idx], columns=["image", "label"]).to_pydict()
        img_data, label = raw_data["image"][0], raw_data["label"][0]

        img = Image.open(io.BytesIO(img_data))

        # Convert grayscale images to RGB
        if img.mode != "RGB":
            img = img.convert("RGB")

        if self.transform:
            img = self.transform(img)

        label = self.classes.index(label)
        return img, label
