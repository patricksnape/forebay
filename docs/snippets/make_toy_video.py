# Toy video, frames and audio under data/, and the datasets that index them (data/vds, mixed_ds, cams, clipds,
# ads). Files: data/videos: 8 H.264 videos (64 or 96 frames, 128x128, 16 fps, AAC track); data/episodes: 4
# episodes seen by two cameras; data/mixed: square and wide videos; data/frames, data/flow: an episode's
# frames as JPEGs and a flow blob per frame; data/audio: 24 FLAC clips of 1 to 6 s.
import glob
import os
import subprocess

import numpy as np

import forebay


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def video(path, frames, source, gop=32, audio_hz=None, size="128x128"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cmd = ["-f", "lavfi", "-i", f"{source}=size={size}:rate=16"]
    if audio_hz:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={audio_hz}:sample_rate=16000", "-c:a", "aac"]
    ffmpeg(*cmd, "-frames:v", str(frames), "-shortest", "-c:v", "libx264", "-g", str(gop), "-pix_fmt", "yuv420p", path)


# data/videos/<label>/<n>.mp4: a folder of videos, labels from the sub-directory.
for i in range(8):
    video(f"data/videos/{'ab'[i % 2]}/{i}.mp4", 64 if i % 4 else 96, ["testsrc2", "mandelbrot"][i % 2], audio_hz=220 * (i + 1))

# data/episodes/{front,side}/<n>.mp4: the same four episodes seen by two cameras.
for i in range(4):
    for cam, source in (("front", "testsrc2"), ("side", "smptebars")):
        video(f"data/episodes/{cam}/{i}.mp4", 64, source)

# data/mixed/<n>.mp4: square (128x128) and wide (192x96) videos, for bucketed sizes.
for i in range(6):
    video(f"data/mixed/{i}.mp4", 64, "testsrc2", size=["128x128", "192x96"][i % 2])

# data/frames/ep<n>/<k>.jpg: the front camera's frames as images (one row per frame, episodes back to back),
# and data/flow/ep<n>/<k>.bin: a 2 x 16 x 16 float32 "flow" blob per frame, for image clips.
for i in range(4):
    os.makedirs(f"data/frames/ep{i}", exist_ok=True)
    os.makedirs(f"data/flow/ep{i}", exist_ok=True)
    ffmpeg("-i", f"data/episodes/front/{i}.mp4", "-q:v", "2", f"data/frames/ep{i}/%03d.jpg")
    for k in range(64):
        np.full((2, 16, 16), i + k / 64, np.float32).tofile(f"data/flow/ep{i}/{k + 1:03d}.bin")

# data/audio/<n>.flac: 24 sines of 1 to 6 seconds.
os.makedirs("data/audio", exist_ok=True)
for i in range(24):
    ffmpeg("-f", "lavfi", "-i", f"sine=frequency={100 * (i + 1)}:duration={1 + i % 6}:sample_rate=16000", f"data/audio/{i:02d}.flac")

# Indexes. index_table resolves relative file paths against the dataset directory, so the files are absolute.
A = os.path.abspath
forebay.index.files("data/vds", "data/videos/**/*.mp4", label="parent", column="media")
forebay.index.files("data/mixed_ds", "data/mixed/*.mp4", column="media")
forebay.index.table("data/cams", {c: [A(f"data/episodes/{c}/{i}.mp4") for i in range(4)] for c in ("front", "side")},
            files={"front": forebay.index.File(), "side": forebay.index.File()})
frames = sorted(glob.glob("data/frames/*/*.jpg"))
flows = sorted(glob.glob("data/flow/*/*.bin"))
forebay.index.table("data/clipds", {"image": [A(p) for p in frames], "flow": [A(p) for p in flows]},
            files={"image": forebay.index.File(), "flow": forebay.index.File()})
clips = sorted(glob.glob("data/audio/*.flac"))
forebay.index.table("data/ads", {"audio": [A(p) for p in clips], "duration": [1 + i % 6 for i in range(len(clips))]},
            files={"audio": forebay.index.File()})

print(len(os.listdir("data/videos/a")) + len(os.listdir("data/videos/b")), "videos,", len(os.listdir("data/audio")), "audio files")
