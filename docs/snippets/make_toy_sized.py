# Index the toy images with their dimensions and two columns for pairs.
# "other" points to the next image and "same" points to the image itself.

import glob
import os

from PIL import Image

import forebay

paths = sorted(glob.glob(os.path.abspath("data/images/*/*.jpg")))
sizes = [Image.open(p).size for p in paths]
rows = {
    "image": paths,
    "other": paths[1:] + paths[:1],
    "same": paths,
    "width": [w for w, h in sizes],
    "height": [h for w, h in sizes],
}
forebay.index.table(
    "data/sized",
    rows,
    file_columns={
        "image": forebay.index.File(),
        "other": forebay.index.File(),
        "same": forebay.index.File(),
    },
)
print(len(paths), "images with width / height")
