import os

import forebay

# A glob; the label is the parent directory (codes of the sorted names).
forebay.index.files("data/ing_glob", "data/images/**/*.jpg", label="parent")
ds = forebay.Dataset("data/ing_glob")
a = forebay.attributes(ds)
print(sorted(a.keys()), a.rows, "rows")
print(forebay.kinds(ds))
print(a.label("class", int(a["label"][0])), "<- name of the first row's class")

# A list of paths (or a .txt with one path per line), another column name, no labels.
paths = [os.path.abspath(f"data/images/cat/{i:03d}.jpg") for i in range(8)]   # (relative ones resolve against the dataset)
forebay.index.files("data/ing_list", paths, column="photo")
pipe = forebay.Pipeline(forebay.Plan(forebay.Dataset("data/ing_list"), batch=4, seed=0)).image(size=64, column="photo").to_numpy(0)
for step, batch in pipe:
    print(step, batch["photo"].shape, sorted(batch))
    break
