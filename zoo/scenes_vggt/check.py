"""VGGT: the project's own loader vs forebay_loader.py. The random choices are compared as distributions (frames and shape
of a step, size of the crops, colour changes), what is computed from them value by value: forebay's crops against Pillow's
bicubic on the same boxes, its depth against the files, its cameras and 3D points against upstream's functions.
python zoo/scenes_vggt/check.py SCENES_DIR INDEX_DIR VGGT_DIR"""
import collections
import os
import random
import sys

import cv2
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report, expected_tv, tv  # noqa: E402

import forebay  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402
from forebay import _sets, augment as A  # noqa: E402

scenes, index_dir, clone = sys.argv[1:4]
reference.use(clone)
# Upstream's functions run here too: OpenCV's threads, once started, would block the workers forked later.
cv2.setNumThreads(0)
r = Report("scenes_vggt")
STEPS = 20000

# 1. A step's frames, shape and scenes: upstream's batch sampler against forebay's plan.
random.seed(0)
np.random.seed(0)
sampler = reference.dynamic(scenes, 0).batch_sampler
shape_of = sampler.sampler.dataset.base_dataset.datasets[0].get_target_shape
theirs, it = [], iter(sampler)
while len(theirs) < 5000:  # (an epoch of its 100,000 samples is about 12,000 steps)
    b = next(it)
    theirs.append((b[0][1], int(shape_of(b[0][2])[0]), len(b)))
theirs = np.asarray(theirs)
pipe = L.pipeline(index_dir)
steps = _sets.planner(pipe)
sizes = np.asarray(L.shapes())
mine = np.asarray([(c, sizes[s][0], n) for c, s, n, _ in (steps.step(i) for i in range(STEPS))])
for name, k in (("frames per scene", 0), ("image height", 1)):
    a, b = (np.bincount(x[:, k] // (1 if k == 0 else 14)) for x in (theirs, mine))
    d = tv(a, b)
    r.check(f"{name} (TV)", d < 2 * expected_tv(len(theirs), np.count_nonzero(a)), tv=d,
            forebay=f"{mine[:, k].min()} to {mine[:, k].max()}", vggt=f"{theirs[:, k].min()} to {theirs[:, k].max()}")
r.check("scenes per step == 48 // frames, in both", all((x[:, 2] == 48 // x[:, 0]).all() for x in (theirs, mine)))

# How often a frame repeats in a sample: numpy's draws, as upstream makes them for its steps, against forebay's plan.
base = sampler.sampler.dataset.base_dataset.datasets[0]


def repeated(ids):
    return len(ids) - len(set(ids))


a = np.mean([repeated(np.random.choice(len(base.scenes[random.randrange(len(base.scenes))][1]), n).tolist())
             for n, _, m in theirs for _ in range(m)])
rows = steps.tables(5000)
of = collections.defaultdict(list)
for key, row in zip(zip(rows["step"], rows["sample"]), rows["row"]):
    of[key].append(row)
b = np.mean([repeated(x) for x in of.values()])
r.check("repeated frames per scene: within 10%", abs(a - b) < 0.1 * a, forebay=float(b), vggt=float(a))

# 2. The crops' sizes: upstream's own processing of a frame, against the crops forebay delivers.
K0 = base.scenes[0][3]
H, W = 640, 480
blank, flat = np.zeros((H, W, 3), np.uint8), np.ones((H, W))


def share(shape, width):
    """The share of the largest box of the output's shape that a crop `width` source pixels wide is."""
    h, w = shape
    return (width / min(W, H * w / h)) ** 2


areas = []
for _ in range(400):
    s = shape_of(round(random.uniform(*reference.ASPECTS), 2))
    out = base.process_one_image(blank, flat, np.eye(4)[:3], K0, np.array([H, W]), s)
    areas.append(share(s, s[1] * K0[0, 0] / out[3][0, 0]))
out = pipe.to_torch("cuda:0", max_failures=0).steps()
got, kept = [], []
for i, (_, b) in zip(range(30), out):
    got.append(np.asarray([share(b["image"].shape[-2:], float(x)) for x in b["crop"][..., 2].flatten()]))
    kept.append(np.asarray(b["scene"].cpu()))
out.close()
q = np.linspace(0.05, 0.95, 19)
a, b = np.quantile(areas, q), np.quantile(np.concatenate(got), q)
r.check("crop's share of the largest box: 5% to 95% quantiles within 0.04", np.abs(a - b).max() < 0.04,
        largest_difference=float(np.abs(a - b).max()), forebay_mean=float(np.concatenate(got).mean()),
        vggt_mean=float(np.mean(areas)))
r.check("a sample's frames are of one scene", all((s == s[:, :1]).all() for s in kept))

# 3. Values: the same step without colour changes, against Pillow, the files and upstream's functions.
from data.dataset_util import depth_to_world_coords_points, threshold_depth_map  # noqa: E402

plain = forebay.Pipeline(pipe.plan, *(forebay.Image(), forebay.Image("depth", role=forebay.Role.DEPTH, belongs_to="image")),
                         forebay.Tensor("K", dtype=forebay.DType.FLOAT32, shape=(3, 3), role=forebay.Role.INTRINSICS,
                                        belongs_to="image"),
                         forebay.Tensor("extrinsic", dtype=forebay.DType.FLOAT32, shape=(3, 4)),
                         forebay.Fields("scene", "frame", "far"))
plain = plain.transform(forebay.RandomResizedCrop(None, scale=(0.5, 0.97), ratio=None, at=forebay.Point("cx", "cy"),
                                                  interpolation=forebay.Interpolation.BICUBIC))
names = forebay.attributes(pipe.plan.dataset).names["scene"]
off = collections.defaultdict(list)
raw = plain.to_torch("cuda:0", max_failures=0).steps()
for _, (_, b) in zip(range(3), raw):
    full = L.points(dict(b))
    b = {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in b.items()}
    full = {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in full.items()}
    h, w = b["image"].shape[-2:]
    for s, f in np.ndindex(*b["row"].shape):
        if f > 3:
            continue
        d = os.path.join(scenes, names[int(b["scene"][s, f])])
        file = f"{int(b['frame'][s, f]):05d}.png"
        x, y, bw, bh = (float(t) for t in b["crop"][s, f])
        im = Image.open(os.path.join(d, "rgb", file)).convert("RGB")
        ref = np.asarray(im.resize((w, h), Image.BICUBIC, box=(x, y, x + bw, y + bh))).transpose(2, 0, 1)
        off["image"].append(np.abs(b["image"][s, f].astype(int) - ref).mean())
        stored = np.asarray(Image.open(os.path.join(d, "depth", file))).astype(np.float64)
        u, v = (np.floor(o + (np.arange(n) + 0.5) * m / n).astype(int) for o, n, m in ((x, w, bw), (y, h, bh)))
        near = threshold_depth_map(stored, min_percentile=-1, max_percentile=98)[v][:, u]
        off["depth"].append((np.abs(full["depth"][s, f] * 1000 - near) > 0.01).mean())
        # Upstream's points from the delivered camera, and the camera from the file's.
        E, k = b["extrinsic"][s, f].astype(np.float64), b["K"][s, f].astype(np.float64)
        world, cam, valid = depth_to_world_coords_points(full["depth"][s, f], E, k)
        off["points"].append(max(np.abs(world - full["world_points"][s, f]).max(),
                                 np.abs(cam - full["camera_points"][s, f]).max()))
        off["valid"].append((valid != full["valid"][s, f]).mean())
        K = next(q[3] for q in base.scenes if q[0] == d)
        want = [K[0, 0] * w / bw, K[1, 1] * h / bh, (K[0, 2] + 0.5 - x) * w / bw - 0.5, (K[1, 2] + 0.5 - y) * h / bh - 0.5]
        off["K"].append(np.abs(np.asarray([k[0, 0], k[1, 1], k[0, 2], k[1, 2]]) - want).max())
raw.close()
r.check("images == Pillow's bicubic on the same boxes (mean levels)", np.mean(off["image"]) < 0.5,
        mean=float(np.mean(off["image"])), worst_image=float(max(off["image"])))
r.check("depth == the file's nearest value below its 98th percentile", np.mean(off["depth"]) < 1e-3,
        pixels_that_differ=float(np.mean(off["depth"])))
r.check("intrinsics follow the crop (pixels)", max(off["K"]) < 0.01, worst=float(max(off["K"])))
r.check("3D points == upstream's depth_to_world_coords_points (metres)", max(off["points"]) < 1e-4,
        worst=float(max(off["points"])), masks_that_differ=float(max(off["valid"])))

# 4. Colours: how often a frame changes, and how often a scene changes as a whole.
ops = next(f.ops for f in pipe._maps if isinstance(f, A.Augment))
n, frames = 20000, 8
p = A.params(ops, np.arange(n * frames), 32, 32, 0, frames)
on = (p["cj_order"] != A._NONE).any(1)
same = (p["cj_factors"].reshape(n, frames, 4) == p["cj_factors"].reshape(n, frames, 4)[:, :1]).all((1, 2))
r.check("share of images jittered (0.9), grey (0.05), of scenes changed as a whole (0.7)",
        max(abs(on.mean() - 0.9), abs(p["gray"].mean() - 0.05), abs(same.mean() - 0.7)) < 0.01,
        jittered=float(on.mean()), grey=float(p["gray"].mean()), whole=float(same.mean()))


# 5. The cameras agree with the depth: a frame's points, seen from another frame of its scene, lie at its depth.
def reprojection(world, valid, depth, K, E):
    err = []
    for s in range(len(world)):
        q = world[s, 0][valid[s, 0]] @ E[s, 1, :, :3].T + E[s, 1, :, 3]
        z = q[:, 2]
        uv = (q @ K[s, 1].T)[:, :2] / z[:, None]
        u, v = uv.round().long().unbind(1)
        ok = (z > 0) & (u >= 0) & (v >= 0) & (u < depth.shape[-1]) & (v < depth.shape[-2])
        d = depth[s, 1, v[ok], u[ok]]
        err.append((d - z[ok])[d > 0].abs())
    return float(torch.cat(err).median())


it = pipe.to_torch("cuda:0", max_failures=0).steps()
mine = np.median([reprojection(*(b[k] for k in ("world_points", "valid", "depth_m", "K", "extrinsic")))
                  for _, (_, b) in zip(range(12), it)])
it.close()
it = iter(reference.loader(scenes, 6, 2))
theirs = np.median([reprojection(*(b[k] for k in ("world_points", "point_masks", "depths", "intrinsics", "extrinsics")))
                    for _, b in zip(range(12), it)])
r.check("one frame's points against another frame's depth (median, metres)", mine < 1.5 * theirs + 0.002,
        forebay=float(mine), vggt=float(theirs))
opt = np.median([reprojection(w, ok, d, K, E) for _, (_, d, K, E, _, w, ok) in zip(range(12), O.loader(scenes, 6, 2))])
r.check("the same for the optimized torch loader", opt < 1.5 * theirs + 0.002, optimized=float(opt))
r.done()
