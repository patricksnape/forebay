# Toy audio: 120 mono 8 kHz FLAC clips of 1 to 12 seconds (a tone each), indexed in place with their durations.
# (Files are listed with absolute paths: relative ones resolve against the dataset directory data/asr.)
import os
import subprocess

import numpy as np

from forebay.tools.index_files import File, index_table

rng = np.random.default_rng(0)
os.makedirs("data/asr_files", exist_ok=True)
rows = []
for i in range(120):
    seconds = float(np.round(rng.uniform(1, 12), 2))
    path = os.path.abspath(f"data/asr_files/{i:03d}.flac")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency={200 + 5 * i}:sample_rate=8000:duration={seconds}", path], check=True)
    rows.append({"audio": path, "duration": seconds})
index_table("data/asr", rows, files={"audio": File()})
