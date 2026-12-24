"""Video fit=fb.Fit.CONTAIN + pad: K400 clips (4:3 / 16:9) into 224 x 224 with pad (10, 20, 30):
bar rows / columns are exactly the pad colour, the picture area matches a reference decode scaled
to fit (PSNR), NVDEC == CPU; fit=fb.Fit.SQUASH unchanged by pad; crop boxes past the frame get the pad
colour there (edge pixels with pad=None). python bench/video/check_fit_pad.py K400_LANCE"""
import sys

import cv2
import numpy as np
import torch
import forebay as fb

uri = sys.argv[1]
ds = fb.Dataset(uri)
_, paths = fb.annotations.row_keys(ds)
attrs = fb.attributes(ds)
W, H = np.asarray(attrs["width"]), np.asarray(attrs["height"])
PAD = (10, 20, 30)


def boxed(boxes):
    """The box of each row as the columns box_x0 .. box_y1 of the annotation set "check_fit_pad", written once."""
    if "box_x0" not in fb.attributes(ds):
        b = np.asarray(boxes, float)
        ann = fb.annotations.annotate(ds, "check_fit_pad")
        ann.from_table({"key": list(paths), **{f"box_{a}": b[:, i].tolist() for i, a in enumerate(("x0", "y0", "x1", "y1"))}},
                       on="key")
        ann.commit()
    return "box"


def take(n=6, fit=fb.Fit.SQUASH, pad=None, decode=fb.VideoDecode.AUTO, crop=None):
    p = (fb.Pipeline(fb.Plan(ds, global_batch_size=4, seed=3, units=fb.Clips(frames=4, stride=4, crop=crop)),
                     fb.Video(decode=decode))
         .transform(fb.Resize((224, 224), fit=fit, fill=pad)).to_torch("cuda:0"))
    out, it = [], p.steps()
    for i, (_, b) in enumerate(it):
        out.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()})
        if i == n - 1:
            break
    it.close()
    return out


def frame(path, k):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    return f[..., ::-1] if ok else None


nv, cpu = take(fit=fb.Fit.CONTAIN, pad=PAD, decode=fb.VideoDecode.NVDEC), take(fit=fb.Fit.CONTAIN, pad=PAD, decode=fb.VideoDecode.CPU)
assert all(torch.equal(a["video"], b["video"]) for a, b in zip(nv, cpu)), "contain: NVDEC != CPU"
checked, psnrs = 0, []
for b in nv:
    for j, r in enumerate(b["row"]):
        w, h = int(W[r]), int(H[r])
        s = min(224 / w, 224 / h)
        cw, ch = w * s, h * s
        # Output pixels entirely outside the scaled frame (with a 1 px margin for filtering).
        y0, y1 = int(np.floor((224 - ch) / 2)) - 1, int(np.ceil((224 + ch) / 2)) + 1
        x0, x1 = int(np.floor((224 - cw) / 2)) - 1, int(np.ceil((224 + cw) / 2)) + 1
        v = b["video"][j].permute(0, 2, 3, 1).cpu().numpy()  # [T, H, W, 3]
        for t in range(v.shape[0]):
            img = v[t]
            bars = np.concatenate([img[:max(y0, 0)].reshape(-1, 3), img[min(y1, 224):].reshape(-1, 3),
                                   img[:, :max(x0, 0)].reshape(-1, 3), img[:, min(x1, 224):].reshape(-1, 3)])
            assert len(bars) > 0, "no bars on a non-square source"
            assert (bars == np.array(PAD, np.uint8)).all(), f"row {r}: bar pixels != pad {np.unique(bars, axis=0)[:3]}"
            k = int(b["frame"][j, t])
            ref = frame(paths[r], k)
            if ref is None:
                continue
            ry0, rx0 = int(round((224 - ch) / 2)), int(round((224 - cw) / 2))
            rh, rw = int(round(ch)), int(round(cw))
            refs = cv2.resize(ref, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
            inner = img[ry0 + 2:ry0 + rh - 2, rx0 + 2:rx0 + rw - 2].astype(np.float32)
            refs = refs[2:rh - 2, 2:rw - 2]
            psnrs.append(10 * np.log10(255 ** 2 / max(((inner - refs) ** 2).mean(), 1e-9)))
            checked += 1
print(f"contain: {checked} frames, bars == pad {PAD}, picture vs reference fit PSNR mean {np.mean(psnrs):.1f} "
      f"min {np.min(psnrs):.1f} dB, NVDEC == CPU")
assert np.min(psnrs) > 25
sq, sqp = take(), take(pad=PAD)
assert all(torch.equal(a["video"], b["video"]) for a, b in zip(sq, sqp)), "pad changed a squash (no crop) batch"
print("squash: pad has no effect without crops or contain")
# Crop boxes reaching past the frame: the right half of each box is outside the frame.
boxes = tuple((float(w) * 0.6, 0.0, float(w) * 1.4, float(h)) for w, h in zip(W, H))
cp = take(crop=boxed(boxes), pad=PAD)
ce = take(crop=boxed(boxes))
right = [b["video"][:, :, :, :, 150:] for b in cp]
assert all((x.permute(0, 1, 3, 4, 2).reshape(-1, 3).cpu().numpy() == np.array(PAD, np.uint8)).all() for x in right), \
    "crop past the frame: not padded"
assert not all(torch.equal(a["video"], b["video"]) for a, b in zip(cp, ce)), "pad=None should clamp, not pad"
print("crops past the frame: pad colour there (pad=None: edge pixels)")
print("ok")
