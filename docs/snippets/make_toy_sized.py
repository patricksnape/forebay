# The dataset data/sized: the toy images indexed with their width and height as
# attributes. Aspect buckets and detection canvases need the sizes, and
# index.files does not read them. Two more image columns make pairs: `other` is
# the next image and `same` is the image itself.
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
