"""Wan text-to-video training input: forebay's media plan vs musubi-tuner's Wan dataset rules, and the cached rows
read back in buckets vs plain Python.

Pixel path (`primed/`, forebay vs musubi-tuner imported by path):
- buckets: forebay's sizes are musubi's `BucketSelector` list; each sample's bucket is musubi's for the stored
  file's size, but for samples between two buckets (musubi takes the nearest in linear w / h, forebay in log
  aspect of the manifest's size; reported, each within 0.03 in log aspect of a tie);
- tiers: each video's clip has the longest of (81, 49, 33, 17) frames musubi's `load_video` gives at 16 fps
  (its `frame_extraction="head"` caches each that fits; the media plan takes the longest);
- epoch 0 (`Last.PARTIAL`): every image and every long-enough video once as a real slot, per key as musubi's
  buckets group them, each step one key at that key's batch size and shape;
- pixels: each image vs musubi's `resize_image_to_bucket` of the same stored JPEG, each clip frame vs the source
  frame it names (`batch["frame"]`) from musubi's `load_video` at the bucket size, in mean levels.

Latent path (`latents/`, written by the cache step, vs plain Python): every step's rows are of one key by their
own columns, the latent is `[B, 16, F', H', W']` of that key with each slot's sum the row's recorded sum, the text
embedding `[B, 512, 4096]` with its length the row's, every row once per epoch under `Last.PARTIAL`; and rank 1 of
two and a resume deliver their part of the plan.

python zoo/t2v_wan/check.py DATA_DIR MUSUBI_REPO
"""
import io
import json
import os
import sys
import tempfile
from collections import Counter

import numpy as np
from PIL import Image

import forebay

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report  # noqa: E402

import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402

root, repo = sys.argv[1:3]
primed, cache = os.path.join(root, "primed"), os.path.join(root, "latents")
r = Report("t2v_wan")
_, mu = R.musubi(repo)
sel = R.selector(repo, L.AREA)
attrs = forebay.attributes(forebay.Dataset(primed))
n = len(attrs["frames"])
is_video = np.asarray(attrs["frames"], np.int64) > 1

# The stored bytes of every row (musubi reads files): one pass in storage order.
stored: dict[int, bytes] = {}
plain = forebay.Plan(forebay.Dataset(primed), global_batch_size=16, shuffle=forebay.Shuffle.NONE,
                     last=forebay.Last.PARTIAL)
for _, b in forebay.Pipeline(plain, forebay.Bytes("image", "video")).to_numpy().epoch(0):
    for row, im, vd in zip(b["row"].tolist(), b["image"], b["video"]):
        stored[row] = bytes(vd if is_video[row] else im)
tmp = tempfile.mkdtemp(prefix="t2v_wan-")


def host(x) -> np.ndarray:
    """A batch value on the host."""
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def video_file(row: int) -> str:
    path = os.path.join(tmp, f"{row}.mp4")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(stored[row])
    return path


# Buckets (the sizes musubi reads, of every row with stored bytes)
ours = L.buckets()
theirs = tuple(sorted(((h, w) for w, h in sel.bucket_resolutions), key=lambda hw: (hw[1], hw[0])))
r.check("bucket sizes are musubi's", ours == theirs, sizes=len(ours))
mp = L.pixel_pipeline(primed, last=forebay.Last.PARTIAL)._media
keys = mp.keys()
ref_bucket, ties = {}, []
for row in range(n):
    # (musubi sizes the stored file: a video's from its index, an image's from its header; the manifest keeps a
    # primed image's source size, whose aspect the media plan reads)
    w, h = (int(attrs["width"][row]), int(attrs["height"][row])) if is_video[row] else \
        Image.open(io.BytesIO(stored[row])).size
    bw, bh = sel.get_bucket_resolution((w, h))
    ref_bucket[row] = (bh, bw)
    if keys[row][0] and (keys[row][1], keys[row][2]) != (bh, bw):
        # How near a tie: each bucket's distance from the item's aspect, in log aspect (forebay's metric).
        d = [abs(np.log(h / w) - np.log(y / x)) for y, x in ((keys[row][1], keys[row][2]), (bh, bw))]
        ties.append((row, w, h, abs(d[0] - d[1])))
agree = sum(1 for row in range(n) if keys[row][0]) - len(ties)
squares = sum(w == h for _, w, h, _ in ties)
near = max((g for *_, g in ties), default=0.0)
r.check("each sample's bucket is musubi's (Buckets(metric=ASPECT)), or a near tie", near < 0.03, agree=agree,
        squares=squares, other_ties=len(ties) - squares, widest_gap=float(near))
if ties:
    r.gap(f"{len(ties)} samples sit between two buckets ({squares} exact squares): a primed image's manifest keeps its "
          "source size, whose aspect its resize rounds; musubi sizes the stored file")

# Tiers
tier_ok = 0
videos = np.flatnonzero(is_video)
for row in videos.tolist():
    frames = mu.load_video(video_file(row), bucket_reso=(32, 32), source_fps=float(attrs["fps"][row]),
                           target_fps=L.FPS)
    tier_ok += R.head_tier(len(frames), L.TIERS) == keys[row][0]
r.check("each video's clip is musubi's longest target frame count", tier_ok == len(videos), videos=len(videos),
        agree=tier_ok)

# Epoch 0: rows, keys, shapes, pixels
pipe = L.pixel_pipeline(primed, last=forebay.Last.PARTIAL).to_torch("cuda:0")
img_err, clip_err, real_keys, shape_ok, steps = [], [], Counter(), True, 0
refs: dict[int, list] = {}
for s, b in pipe.epoch(0):
    steps += 1
    px = b["video"].cpu().numpy()
    f = int(b["frames"])
    idx = host(b["frame"]).reshape(len(b["row"]), -1) if f > 1 else None
    for i, (row, real) in enumerate(zip(b["row"].tolist(), b["real"].tolist())):
        key = keys[row]
        want = (L.batch_table(ours)[key], f, 3, key[1], key[2])
        shape_ok &= px.shape == want and f == key[0]
        if not real:
            continue
        real_keys[key] += 1
        got = px[i].transpose(0, 2, 3, 1).astype(np.float32)
        if f == 1:
            img = Image.open(io.BytesIO(stored[row])).convert("RGB")
            ref = mu.resize_image_to_bucket(img, (key[2], key[1])).astype(np.float32)
            img_err.append(float(np.abs(got[0] - ref).mean()))
        else:
            ref = refs.setdefault(row, mu.load_video(video_file(row), bucket_reso=(key[2], key[1])))
            clip_err.append(float(np.mean([np.abs(got[k] - ref[j].astype(np.float32)).mean()
                                           for k, j in enumerate(idx[i].tolist())])))
            refs.pop(row)
r.check("steps are the plan's", steps == mp.steps(0), steps=steps)
r.check("each step one key, at its batch size and shape", shape_ok)
want_keys = Counter((int(attrs["frames"][row]) if not is_video[row] else keys[row][0], *ref_bucket[row])
                    for row in range(n) if keys[row][0])
diff = sum((want_keys - real_keys).values())
once = sum(real_keys.values()) == sum(1 for row in range(n) if keys[row][0])
r.check("epoch 0: every sample once, per key as musubi buckets them (but the ties)", once and diff <= len(ties),
        samples=sum(real_keys.values()), keys=len(real_keys), off=diff)
r.check("images vs musubi resize_image_to_bucket (levels)", np.median(img_err) < 2.0 and max(img_err) < 8.0,
        images=len(img_err), median=float(np.median(img_err)), worst=max(img_err))
r.check("clip frames vs musubi load_video at the bucket (levels)", np.median(clip_err) < 2.0 and max(clip_err) < 8.0,
        clips=len(clip_err), median=float(np.median(clip_err)), worst=max(clip_err))

# Latent path
if not os.path.exists(os.path.join(cache, "_forebay")):
    with open(os.path.join(root, "captions.json")) as f:
        L.cache_latents(primed, cache, json.load(f))
ca = forebay.attributes(forebay.Dataset(cache))
cn = len(ca["frames"])


def plain_key(row: int) -> tuple[int, int, int]:
    return int(ca["frames"][row]), int(ca["height"][row]), int(ca["width"][row])


def check_latents(mp_l, got, rank):
    ok, counts = True, Counter()
    table = L.batch_table(ours)
    for s, b in got:
        v = mp_l.view(1, s)
        mine = v["rank"] == rank
        rows = b["row"].tolist()
        ok &= rows == v["row"][mine].tolist()
        ks = {plain_key(x) for x in rows}
        ok &= len(ks) == 1
        key = ks.pop()
        lat, t5 = (b[k].float().cpu().numpy() for k in ("latent", "t5"))
        lens = np.asarray(b["t5_len"])
        ok &= lat.shape == (table[key], L.CHANNELS, *L.latent_lengths(*key))
        ok &= t5.shape == (table[key], L.TEXT_MAX, L.TEXT_DIM)
        for i, (x, real) in enumerate(zip(rows, b["real"].tolist())):
            ok &= bool(np.isclose(lat[i].astype(np.float64).sum(), ca["latent_sum"][x], rtol=1e-6))
            ok &= lens[i] == int(ca["text_words"][x]) and not t5[i, lens[i] :].any()
            if real:
                counts[x] += 1
    return ok, counts


mp_l = L.latent_pipeline(cache, last=forebay.Last.PARTIAL)._media
got = list(L.latent_pipeline(cache, last=forebay.Last.PARTIAL).to_torch("cuda:0").epoch(0))
ok, counts = check_latents(mp_l, got, 0)
r.check("latents: each step one key by its rows' columns, of its shape, each slot its row's", ok, steps=len(got))
r.check("latents: every cached row once in epoch 0", counts == Counter(range(cn)), rows=cn)
r.check("latents: keys as plain Python groups them",
        Counter(plain_key(x) for x in counts.elements()) == Counter(plain_key(x) for x in range(cn)))
two = L.latent_pipeline(cache, world=2, rank=1)
it = two.to_torch("cuda:0").steps(start_step=3)
ok2, _ = check_latents(two._media, [next(it) for _ in range(8)], 1)
it.close()
r.check("latents: rank 1 of 2 from step 3 delivers its part of the plan", ok2)
# The optimized torch loader stops musubi's decode at the clip's last frame: the same clip.
same = 0
clips = [row for row in videos.tolist() if keys[row][0]]
for row in clips:
    f, h, w = keys[row]
    kw = dict(bucket_reso=(w, h), source_fps=float(attrs["fps"][row]), target_fps=L.FPS)
    a, b = mu.load_video(video_file(row), end_frame=f, **kw), mu.load_video(video_file(row), **kw)[:f]
    same += len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
r.check("optimized torch: clips == musubi's whole decode, cut", same == len(clips), clips=len(clips), equal=same)
r.done()
