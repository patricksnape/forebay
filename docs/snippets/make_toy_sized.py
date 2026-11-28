# data/sized: the toy images indexed with their width / height as attributes (what aspect buckets and
# detection canvases need; index_files does not read image sizes), plus two more image columns for pairs (the next image, and the same one).
import glob
import os

from PIL import Image

from forebay.tools.index_files import File, index_table

paths = sorted(glob.glob(os.path.abspath("data/images/*/*.jpg")))
sizes = [Image.open(p).size for p in paths]
rows = {"image": paths, "other": paths[1:] + paths[:1], "same": paths,
        "width": [w for w, h in sizes], "height": [h for w, h in sizes]}
index_table("data/sized", rows, files={"image": File(), "other": File(), "same": File()})
print(len(paths), "images with width / height")
