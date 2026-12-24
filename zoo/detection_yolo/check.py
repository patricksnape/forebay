"""YOLO (ultralytics) Mosaic + RandomPerspective: forebay's mosaic stage vs ultralytics' own
Mosaic / RandomPerspective classes replayed with forebay's draws (partners, centre, matrix): the
mosaic image, boxes and classes; and the draw distributions (centre U[s/2, 3s/2), scale
U(0.5, 1.5), translation s x U(0.4, 0.6)).
python zoo/detection_yolo/check.py YOLO_DIR (from prepare.py)"""
import copy
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report  # noqa: E402

import forebay  # noqa: E402
import forebay_loader as L  # noqa: E402
from forebay import mosaic as MO  # noqa: E402

uri = os.path.join(sys.argv[1], "index")
r = Report("detection_yolo")
import ultralytics.data.augment as UA  # noqa: E402
from ultralytics.utils.instance import Instances  # noqa: E402

raw = L.pipeline(uri, batch=16, mosaic=False)
it = raw.to_torch("cuda:0").steps()
_, b = next(it)
it.close()
for k in ("boxes", "cls"):  # (each image's own, without the padding)
    b[k] = [v[:n] for v, n in zip(b[k].cpu(), b["boxes_len"].tolist())]
m = forebay.Mosaic(imgsz=L.S)
draws = b["draw"]
img, boxes, cls = MO.apply(b["image"], np.asarray(b["image_size"]), b["boxes"], b["cls"], m, draws)
pr = MO.params(m, draws)
sizes = np.asarray(b["image_size"])


class FakeDS:
    cache = "disk"
    buffer = []

    def __init__(self, labels):
        self.labels = labels

    def get_image_and_label(self, i):
        return copy.deepcopy(self.labels[i])  # (ultralytics pads a patch's Instances in place)


def label(j):
    h, w = sizes[j]
    im = b["image"][j, :, :h, :w].permute(1, 2, 0).cpu().numpy()[..., ::-1].copy()  # (ultralytics: BGR)
    return {"img": im, "resized_shape": (int(h), int(w)), "ori_shape": (int(h), int(w)), "im_file": str(j),
            "cls": np.asarray(b["cls"][j]).reshape(-1, 1).astype(np.float32),
            "instances": Instances(np.asarray(b["boxes"][j], np.float32).reshape(-1, 4), np.zeros((0, 1000, 2), np.float32),
                                   bbox_format="xyxy", normalized=False)}


labels = [label(j) for j in range(len(draws))]
pix, box_ok, n_ok = [], True, True
for i in range(len(draws)):
    ds = FakeDS(labels)
    mos = UA.Mosaic(ds, imgsz=L.S, p=1.0)
    mos.get_indexes = lambda i=i: [int(x) for x in pr["partners"][i]]
    seq = iter([0.0, float(pr["yc"][i]), float(pr["xc"][i])])  # (p check, then the centre)
    orig_uniform = random.uniform
    random.uniform = lambda a, c: next(seq)  # the centre draws (yc, xc)
    try:
        lab = mos(copy.deepcopy(labels[i]))
    finally:
        random.uniform = orig_uniform
    rp = UA.RandomPerspective(degrees=0.0, translate=0.1, scale=0.5, size=(L.S, L.S))
    rp._compute_affine_matrix = lambda img, size, i=i: (pr["M"][i].astype(np.float32), float(pr["scale"][i]))
    lab = rp(lab)
    # RandomHSV (np.random.uniform gains) and RandomFlip (random.random() < p), replayed.
    hsv = UA.RandomHSV(hgain=0.015, sgain=0.7, vgain=0.4)
    orig_np_uniform = np.random.uniform
    np.random.uniform = lambda a, c, n: pr["gains"][i] / np.array([0.015, 0.7, 0.4])
    try:
        lab = hsv(lab)
    finally:
        np.random.uniform = orig_np_uniform
    flip = UA.RandomFlip(p=0.5, direction="horizontal")
    orig_random = random.random
    random.random = lambda: 0.0 if pr["flip"][i] else 1.0
    try:
        lab = flip(lab)
    finally:
        random.random = orig_random
    lab["instances"].convert_bbox(format="xyxy")
    ref = lab["img"][..., ::-1].astype(np.float32)
    got = img[i].permute(1, 2, 0).cpu().numpy().astype(np.float32)
    pix.append(np.abs(got - ref).mean())
    rb = lab["instances"].bboxes
    n_ok &= len(rb) == len(boxes[i])
    if len(rb) == len(boxes[i]) and len(rb):
        box_ok &= np.allclose(rb, boxes[i].numpy(), atol=0.05)
        box_ok &= np.array_equal(lab["cls"].reshape(-1).astype(np.int64), cls[i].numpy())
r.check("mosaic + perspective + HSV + flip vs ultralytics (same draws), mean abs uint8", np.mean(pix) < 0.05,
        mean=float(np.mean(pix)), worst=float(max(pix)))
r.check("kept boxes: same count per image as ultralytics", bool(n_ok))
r.check("boxes and classes == ultralytics (same draws)", bool(box_ok))
P = MO.params(m, np.arange(20000))
c = np.concatenate([P["xc"], P["yc"]])
r.check("centre ~ U[s/2, 3s/2)", abs(c.mean() - L.S) < 4 and c.min() >= L.S // 2 and c.max() < 3 * L.S // 2,
        mean=float(c.mean()))
r.check("scale ~ U(0.5, 1.5)", abs(P["scale"].mean() - 1) < 0.01 and P["scale"].min() >= 0.5 and P["scale"].max() <= 1.5)
tx = P["M"][:, 0, 2] + P["scale"] * L.S  # (M = T R C: tx = T - s x size / 2, size 2s)
r.check("translation ~ s x U(0.4, 0.6)", abs(tx.mean() / L.S - 0.5) < 0.005 and tx.min() / L.S >= 0.4 - 1e-9
        and tx.max() / L.S <= 0.6 + 1e-9)
# The optimized torch loader is ultralytics' own with cache="ram": the images it keeps are those it would load.
import reference as R  # noqa: E402

plain, ram = R.dataset(sys.argv[1], 16), R.dataset(sys.argv[1], 16, cache="ram")
pick = range(0, len(plain), len(plain) // 200)
same = all(np.array_equal(plain.load_image(i)[0], ram.load_image(i)[0]) for i in pick)
names = [[type(t).__name__ for t in d.transforms.transforms] for d in (plain, ram)]
r.check("optimized torch: cached images == ultralytics' loaded ones, same transforms", same and names[0] == names[1],
        images=len(pick))
r.gap("partners come from the batch; ultralytics draws them from a buffer of recently loaded images")
r.gap("CopyPaste and MixUp after the mosaic (ultralytics defaults 0): not forebay ops yet")
r.gap("RandomHSV's HSV -> RGB is OpenCV's float path in float32 on the GPU: 1 level on ~0.02% of pixels")
r.done()
