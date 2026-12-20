import os

import numpy as np
from PIL import Image

import forebay

# A layout with more in its paths than the class: class / session / frame.
for cls, session, frame in [
    ("ant", "s1", 0),
    ("zebra", "s2", 1),
    ("ant", "s1", 2),
]:
    os.makedirs(f"data/tpl/train/{cls}/{session}", exist_ok=True)
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(
        f"data/tpl/train/{cls}/{session}/{frame}.jpg"
    )
os.makedirs("data/tpl/val/zebra/s9", exist_ok=True)
Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(
    "data/tpl/val/zebra/s9/7.jpg"
)

layout = forebay.index.Template(
    "{class}/{session}/{frame:d}.jpg", label="class"
)
forebay.index.files(
    "data/tpl-train", "data/tpl/train/**/*.jpg", fields_from_path=layout
)
train = forebay.Dataset("data/tpl-train")
for r in (0, 1):
    print({k: train[r][k] for k in ("class", "session", "frame", "label")})

# The validation split codes its classes as training does.
val_layout = forebay.index.Template(
    "{class}/{session}/{frame:d}.jpg", label="class", classes=train.classes
)
forebay.index.files(
    "data/tpl-val", "data/tpl/val/**/*.jpg", fields_from_path=val_layout
)
print(
    "classes:",
    train.classes,
    "| val codes follow train's:",
    [forebay.Dataset("data/tpl-val")[0]["label"]],
)
