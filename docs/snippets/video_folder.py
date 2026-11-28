import itertools
import os

import forebay as fb
from forebay.tools.index_files import index_files

# A folder of videos, read in place: no ingest step. Labels come from the first sub-directory.
folder = fb.Dataset("data/videos", kind=fb.SourceKind.FOLDER)
plan = fb.Plan(folder, batch=4, seed=0)
pipe = fb.Pipeline(plan).video(frames=8, stride=2, size=64).to_torch("cuda:0")

for step, batch in itertools.islice(pipe, 2):
    print(step, batch["video"].shape, batch["video"].dtype, batch["label"].tolist(), batch["row"])
    print("  first clip: starts at", round(batch["start"][0], 2), "s, source frames", batch["frame"][0].tolist())

# The same videos indexed once (a manifest and a media index per file; the files stay where they are).
index_files("data/vds_demo", "data/videos/**/*.mp4", label="parent", column="media")
indexed = fb.Dataset("data/vds_demo")
print(sorted(os.listdir("data/vds_demo")))
print({k: v[:3].tolist() for k, v in fb.Pipeline(fb.Plan(indexed, batch=1)).video().attributes().values.items()
       if k in ("duration", "fps", "frames", "width")})
