"""TalkVerse's own training dataset (snap-research/TalkVerse, `wan/src/dataset_resolution_bins.py`), loaded from a
clone of the repository whose path is given (its licence is non-commercial: nothing of it is copied here).

The class is loaded by file path: the `wan.src` package's `__init__` imports a `dataset` module the repository does
not contain. TalkVerse's training script (scripts/train_s2v_5b_ddp.sh) uses 72 frames, size bucket fasttalk-720 and,
for long clips, 73 frames of FramePack motion context; this entry uses `always_use_motion_frames=True`, so every clip
is 145 frames (73 + 72).

Upstream (README.md links each line, and says where this differs):
https://github.com/snap-research/TalkVerse/tree/3607ff253f01fdbe73b56fcf6dba56612384ed89
"""
import importlib.util
import os

NUM_FRAMES, MOTION = 72, 73
FPS = 25
# (vae_t_stride * (sample_offset - sample_window_size): frames kept free after the clip, from the class's defaults)
MARGIN = 4 * (15 - 5)


def module(repo: str):
    """TalkVerse's dataset module, from the clone at `repo`."""
    path = os.path.join(repo, "wan", "src", "dataset_resolution_bins.py")
    spec = importlib.util.spec_from_file_location("talkverse_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dataset(root: str, repo: str, size_bucket: str = "fasttalk-720"):
    """TalkVerse's `VideoDatasetWithContextDynamicReso` over the stand-in dataset at `root` (prepare.py)."""
    os.makedirs("misc", exist_ok=True)  # (it appends skipped clips to ./misc/error_text.txt)
    text = os.path.join(root, "text_embeddings")
    return module(repo).VideoDatasetWithContextDynamicReso(
        base_path=root, metadata_path=[os.path.join(root, "metadata.csv")], num_frames=NUM_FRAMES,
        num_motion_frames=MOTION, always_use_motion_frames=True, size_bucket=size_bucket, text_embedding_path=text,
        panda_text_embedding_path=text, random_sample_cond_image=True)


def bucket_hw(width: int, height: int, repo: str, size_bucket: str = "fasttalk-720") -> tuple[int, int]:
    """The (h, w) TalkVerse resizes a video of `width` x `height` to: the bucket whose key is nearest h / w."""
    mod = module(repo)
    table = {"fasttalk-480": mod.ASPECT_RATIO_627_FALLBACK, "fasttalk-720": mod.ASPECT_RATIO_960_FALLBACK}[size_bucket]
    ratio = height / width
    key = min(table, key=lambda k: abs(float(k) - ratio))
    h, w = table[key][0]
    return h, w
