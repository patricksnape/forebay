"""The t2v_wan data: videos from one OpenVid-1M-wds shard and images from PD12M, primed for Wan training.

1. `raw/`: the shard's first N_VIDEOS clips (mp4 + caption) and N_IMAGES PD12M images, indexed in place
   (`forebay.index.table`): one table of image rows and video rows, each row's other column empty. An image row
   records its size and one frame; a video row's frames, rate and size come from its media index.
2. `primed/`: `forebay.prime` of `raw/`, the videos re-encoded as H.264 (`forebay.writer.Video`: OpenVid holds
   MPEG-4 Part 2 clips, which NVDEC does not decode) with a keyframe every second, both media at a short side of at
   most 480 (Wan 480p buckets need no more).
3. `captions.json`: each raw row's caption. `latents/`: the cache step (`forebay_loader.cache_latents`): each image and each clip musubi-tuner would cache,
   with a stand-in VAE latent and text embedding (see the README).

OpenVid-1M (CC-BY-4.0) and PD12M (CC0 images, CDLA-Permissive-2.0 metadata): nothing is redistributed.

python zoo/t2v_wan/prepare.py OPENVID_TAR PD12M_DIR OUT_DIR [N_VIDEOS] [N_IMAGES]
"""
import json
import os
import sys
import tarfile

import pandas as pd

import forebay
from forebay import writer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import forebay_loader as L  # noqa: E402

SHORT_SIDE = 480


def extract(tar: str, out: str, n: int) -> list[tuple[str, str]]:
    """The shard's first `n` clips, as (mp4 path, caption)."""
    os.makedirs(out, exist_ok=True)
    got: dict[str, dict[str, str]] = {}
    with tarfile.open(tar) as t:
        for m in t:
            key, ext = os.path.splitext(os.path.basename(m.name))
            if ext not in (".mp4", ".json"):
                continue
            if key not in got and len([k for k, v in got.items() if "mp4" in v and "json" in v]) >= n:
                break
            f = t.extractfile(m)
            assert f is not None
            data = f.read()
            if ext == ".mp4":
                path = os.path.join(out, key + ".mp4")
                if not os.path.exists(path):
                    with open(path, "wb") as fh:
                        fh.write(data)
                got.setdefault(key, {})["mp4"] = path
            else:
                got.setdefault(key, {})["json"] = json.loads(data).get("caption", "")
    done = sorted(k for k, v in got.items() if "mp4" in v and "json" in v)[:n]
    return [(got[k]["mp4"], got[k]["json"]) for k in done]


def is_jpeg(path: str) -> bool:
    """Whether the file is a JPEG (PD12M lists a few GIFs as JPEG files; forebay decodes no GIF)."""
    with open(path, "rb") as f:
        return f.read(3) == b"\xff\xd8\xff"


def main(tar: str, pd12m: str, out: str, n_videos: int = 120, n_images: int = 600) -> None:
    raw, primed = os.path.join(out, "raw"), os.path.join(out, "primed")
    if not os.path.exists(os.path.join(raw, "_forebay")):
        clips = extract(tar, os.path.join(out, "videos"), n_videos)
        meta = pd.read_parquet(os.path.join(pd12m, "metadata.parquet")).sort_values("id")
        meta = meta[[is_jpeg(os.path.join(pd12m, "images", f"{i}.jpeg")) for i in meta.id]].head(n_images)
        rows: dict[str, list] = {k: [] for k in ("image", "video", "frames", "fps", "width", "height", "caption")}
        for path, caption in clips:
            for k, v in (("image", None), ("video", path), ("frames", None), ("fps", None), ("width", None),
                         ("height", None), ("caption", caption)):  # (a video's own, from its media index)
                rows[k].append(v)
        for m in meta.itertuples():
            for k, v in (("image", os.path.join(pd12m, "images", f"{m.id}.jpeg")), ("video", None), ("frames", 1),
                         ("fps", 0.0), ("width", int(m.width)), ("height", int(m.height)), ("caption", m.caption)):
                rows[k].append(v)
        forebay.index.table(raw, rows, file_columns={"image": forebay.index.File(), "video": forebay.index.File()})
        with open(os.path.join(out, "captions.json"), "w") as f:
            json.dump(rows["caption"], f)
    if not os.path.exists(os.path.join(primed, "_forebay")):
        forebay.prime(forebay.Dataset(raw), primed, transcode={
            "video": writer.Video(gop=1.0, short_side=SHORT_SIDE, workers=6),
            "image": writer.Image(forebay.Codec.JPEG, quality=92, short_side=SHORT_SIDE)})
    with open(os.path.join(out, "captions.json")) as f:
        L.cache_latents(primed, os.path.join(out, "latents"), json.load(f))
    print(f"{out}: raw/ (in place), primed/ (H.264, short side <= {SHORT_SIDE}), latents/ (cached)")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], *(int(x) for x in a[3:5]))
