"""musubi-tuner's Wan dataset rules (kohya-ss/musubi-tuner, `src/musubi_tuner/dataset/`), imported from a clone by
path (the repository has no root licence file; nothing of it is copied here):

- `bucket.BucketSelector(resolution, architecture="wan")`: bucket sizes at a fixed area, every side a multiple of 16,
  and each item's bucket the one nearest its aspect ratio (linear width / height);
- `media_utils.load_video(path, bucket_reso=, source_fps=, target_fps=)`: a video's frames, each resized to the
  bucket (`resize_image_to_bucket`: scale to cover, LANCZOS up or INTER_AREA down, centre crop), with frames
  dropped from `source_fps` to `target_fps`;
- `image_video_dataset.VideoDataset` with `frame_extraction="head"`: a clip of each of `target_frames` the video's
  frames hold, every one from frame 0. forebay's media plan takes one clip per video and epoch, of the longest of
  them (the rule this entry follows); the check compares that one.

Upstream (README.md links each line, and says where this differs):
https://github.com/kohya-ss/musubi-tuner/tree/f8a1b03794a49239a3539015075f5123d6c07d66
"""
import os
import sys


def musubi(src: str):
    """musubi-tuner's `bucket` and `media_utils` modules, from the clone at `src` (its `src/` directory)."""
    sys.path.insert(0, os.path.join(src, "src") if os.path.isdir(os.path.join(src, "src")) else src)
    from musubi_tuner.dataset import bucket, media_utils

    return bucket, media_utils


def selector(src: str, area: tuple[int, int]):
    """musubi-tuner's Wan bucket selector at `area` (width, height)."""
    bucket, _ = musubi(src)
    return bucket.BucketSelector(area, architecture="wan")


def head_tier(frames_at_target: int, tiers: tuple[int, ...]) -> int:
    """The longest of `target_frames=tiers` a video of `frames_at_target` frames holds (`frame_extraction="head"`
    caches each that fits), else 0."""
    return max((t for t in tiers if t <= frames_at_target), default=0)
