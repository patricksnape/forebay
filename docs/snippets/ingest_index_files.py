import os

import forebay as fb
from forebay.tools.index_files import index_files

# A glob; the label is the parent directory (codes of the sorted names).
index_files("data/ing_glob", "data/images/**/*.jpg", label="parent")
ds = fb.Dataset("data/ing_glob")
a = fb.attributes(ds)
print(sorted(a.keys()), a.rows, "rows")
print(fb.kinds(ds))
print(a.label("class", int(a["label"][0])), "<- name of the first row's class")

# A list of paths (or a .txt with one path per line), another column name, no labels.
paths = [os.path.abspath(f"data/images/cat/{i:03d}.jpg") for i in range(8)]   # (relative ones resolve against the dataset)
index_files("data/ing_list", paths, column="photo")
pipe = fb.Pipeline(fb.Plan(fb.Dataset("data/ing_list"), batch=4, seed=0)).image(size=64, column="photo").to_numpy(0)
for step, batch in pipe:
    print(step, batch["photo"].shape, sorted(batch))
    break
