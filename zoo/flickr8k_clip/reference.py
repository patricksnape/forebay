"""The canonical loader: CLIP training on Flickr8k from lance-deeplearning-recipes.

Its `load_image`, `load_caption`, transforms and `CLIPLanceDataset`, as written in
https://github.com/lancedb/lance-deeplearning-recipes/blob/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/clip-training/clip-training.ipynb.
Each item is two `take`s from the Lance dataset: the image, decoded with OpenCV, and the longest of its five
captions, tokenised with bert-base-cased. A torch DataLoader batches 32, unshuffled.

Upstream (README.md links each line, and says where this differs):
https://github.com/lancedb/lance-deeplearning-recipes/tree/27ddd608177205cc6f6fc9302f38b2d9df6dd56c
"""

import cv2
import lance
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoTokenizer


class Config:
    img_size = (128, 128)
    bs = 32
    max_len = 18
    text_encoder_model = "bert-base-cased"


def load_image(ds, idx):
    # Utility function to load an image at an index and convert it from bytes format to img format
    raw_img = ds.take([idx], columns=["image"]).to_pydict()
    raw_img = np.frombuffer(b"".join(raw_img["image"]), dtype=np.uint8)
    img = cv2.imdecode(raw_img, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def load_caption(ds, idx):
    # Utility function to load an image's caption. Currently we return the longest caption of all
    captions = ds.take([idx], columns=["captions"]).to_pydict()["captions"][0]
    return max(captions, key=len)


train_augments = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Resize(Config.img_size),
        transforms.Normalize([0.5], [0.5]),
    ]
)


class CLIPLanceDataset(Dataset):
    """Custom Dataset to load images and their corresponding captions"""

    def __init__(self, lance_path, max_len=18, tokenizer=None, transforms=None):
        self.ds = lance.dataset(lance_path)
        self.max_len = max_len
        self.tokenizer = (
            AutoTokenizer.from_pretrained("bert-base-cased") if not tokenizer else tokenizer
        )
        self.transforms = transforms

    def __len__(self):
        return self.ds.count_rows()

    def __getitem__(self, idx):
        # Load the image
        img = load_image(self.ds, idx)
        caption = load_caption(self.ds, idx)

        # Tokenize the caption
        caption = self.tokenizer(
            caption,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        # Flatten the tokenized captions otherwise they cause errors during training
        for k, v in caption.items():
            caption[k] = v.flatten()

        # Apply transformations to the images
        if self.transforms:
            img = self.transforms(img)

        return img, caption
