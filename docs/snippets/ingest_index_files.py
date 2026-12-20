import os

import forebay

# A glob, labelled by parent directory. The labels are codes of the sorted
# directory names.
indexed = forebay.index.files(
    "data/ing_glob",
    "data/images/**/*.jpg",
    fields_from_path=forebay.index.IMAGE_FOLDER,
)
# (forebay.Dataset("data/ing_glob"), ready for forebay.Plan)
ds = indexed.dataset
a = forebay.attributes(ds)
print(sorted(a.keys()), a.rows, "rows")
print(forebay.kinds.kinds(ds))
print(a.label("class", int(a["label"][0])), "<- name of the first row's class")

# A list of paths (or a .txt with one path per line), another column name, no
# labels. Relative paths would resolve against the dataset.
paths = [os.path.abspath(f"data/images/cat/{i:03d}.jpg") for i in range(8)]
forebay.index.files("data/ing_list", paths, column="photo")
pipe = (
    forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset("data/ing_list"), global_batch_size=4, seed=0
        ),
        forebay.Image("photo"),
    )
    .transform(
        forebay.RandomResizedCrop(64), forebay.HFlip(), columns=["photo"]
    )
    .to_numpy(0)
)
for step, batch in pipe:
    print(step, batch["photo"].shape, sorted(batch))
    break
