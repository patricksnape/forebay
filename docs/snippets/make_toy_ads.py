# Create 24 FLAC files of 1 to 6 seconds, one tone each, and index them in
# data/ads. The index records each file's duration.
import os
import subprocess

import forebay

os.makedirs("data/audio", exist_ok=True)
for i in range(24):
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={100 * (i + 1)}:duration={1 + i % 6}:sample_rate=16000",
            f"data/audio/{i:02d}.flac",
        ],
        check=True,
    )
forebay.index.files("data/ads", "data/audio/*.flac", column="audio")
print(len(forebay.Dataset("data/ads")), "recordings")
