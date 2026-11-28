import glob
import os

import forebay as fb
from forebay.tools.index_files import index_files

root = "data/ann_vid"
index_files(root, "data/videos/*/*.mp4", column="video", label="parent")
ds = fb.Dataset(root)
videos = sorted(glob.glob(os.path.abspath("data/videos/*/*.mp4")))

# Time ranges in seconds, several per video, each with its own attributes.
ann = fb.annotate(ds, "actions")
ann.from_table({"path": [v for v in videos for _ in (0, 1)],
                "t0": [0.0, 2.5] * len(videos), "t1": [2.0, 4.0] * len(videos),
                "action": ["walk", "jump"] * len(videos), "score": [0.9, 0.4] * len(videos)},
               on="path", start="t0", end="t1",
               columns={"action": fb.Category(), "score": fb.Numeric()})
ann.commit()

# Units are the intervals: an epoch is the intervals that pass `where`, one clip each.
plan = fb.Plan(ds, batch=4, seed=0, units=fb.Intervals("actions"), where="score > 0.5 and action == 'walk'")
pipe = fb.Pipeline(plan).video(frames=8, size=64, column="video").to_torch("cuda:0")
print(pipe.steps_per_epoch() * 4, "units per epoch (8 videos x 2 intervals, half pass)")
for step, batch in pipe:
    print(tuple(batch["video"].shape), "starts (s):", [round(float(s), 2) for s in batch["start"]])
    break
