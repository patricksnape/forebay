# --8<-- [start:folder]
import itertools
import os

import forebay

# A folder of videos, read in place with no ingest step. Labels come from the
# first sub-directory.
folder = forebay.Dataset("data/videos", kind=forebay.SourceKind.FOLDER)
plan = forebay.Plan(
    folder,
    global_batch_size=4,
    seed=0,
    units=forebay.Clips(frames=8, stride=2),
)
pipe = (
    forebay.Pipeline(plan, forebay.Video(), forebay.Fields("label"))
    .transform(forebay.Resize((64, 64)))
    .to_torch("cuda:0")
)

for step, batch in itertools.islice(pipe.steps(), 2):
    print(
        step,
        batch["video"].shape,
        batch["video"].dtype,
        batch["label"].tolist(),
        batch["row"].tolist(),
    )
    print(
        "  first clip: starts at",
        round(float(batch["start"][0]), 2),
        "s, source frames",
        batch["frame"][0].tolist(),
    )
# --8<-- [end:folder]

# --8<-- [start:index]
# The same videos indexed once. Indexing writes a manifest and a media index per
# file, and the files stay where they are.
forebay.index.files(
    "data/vds_demo",
    "data/videos/**/*.mp4",
    fields_from_path=forebay.index.PARENT,
    column="media",
)
indexed = forebay.Dataset("data/vds_demo")
print(sorted(os.listdir("data/vds_demo")))
print(
    {
        k: v[:3].tolist()
        for k, v in forebay.attributes(indexed).values.items()
        if k in ("duration", "fps", "frames", "width")
    }
)
# --8<-- [end:index]
