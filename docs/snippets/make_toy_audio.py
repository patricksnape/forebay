# Toy audio: 120 mono 8 kHz FLAC clips of 1 to 12 seconds, one tone each,
# indexed in place as the dataset data/asr with their durations. The files are
# listed with absolute paths, because relative paths resolve against the dataset
# directory.
import os
import subprocess

import numpy as np

import forebay

rng = np.random.default_rng(0)
os.makedirs("data/asr_files", exist_ok=True)
rows = []
for i in range(120):
    seconds = float(np.round(rng.uniform(1, 12), 2))
    path = os.path.abspath(f"data/asr_files/{i:03d}.flac")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={200 + 5 * i}:sample_rate=8000:duration={seconds}",
            path,
        ],
        check=True,
    )
    rows.append({"audio": path, "duration": seconds})
forebay.index.table(
    "data/asr", rows, file_columns={"audio": forebay.index.File()}
)
