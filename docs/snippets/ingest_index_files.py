import os

import forebay

# A glob, labelled by parent directory. The labels are codes of the sorted directory names.
forebay.index.files("data/ing_glob", "data/images/**/*.jpg", path=forebay.index.IMAGE_FOLDER)
ds = forebay.Dataset("data/ing_glob")
a = forebay.attributes(ds)
print(sorted(a.keys()), a.rows, "rows")
print(forebay.kinds.kinds(ds))
print(a.label("class", int(a["label"][0])), "<- name of the first row's class")

# A list of paths (or a .txt with one path per line), another column name, no labels.
# Relative paths would resolve against the dataset.
paths = [os.path.abspath(f"data/images/cat/{i:03d}.jpg") for i in range(8)]
forebay.index.files("data/ing_list", paths, column="photo")
pipe = (
    forebay.Pipeline(forebay.Plan(forebay.Dataset("data/ing_list"), batch=4, seed=0))
    .image(column="photo")
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip(), columns=["photo"])
    .to_numpy(0)
)
for step, batch in pipe:
    print(step, batch["photo"].shape, sorted(batch))
    break
