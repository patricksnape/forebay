"""Driving (Argoverse 2 Sensor val, mmdet3d CBGS): forebay Balance(multi=forebay.Multi.SUM) vs CBGSDataset
(ported): expected uses per sample, epoch length, per-class occurrence share, with uses measured
over 40 epochs (forebay plan) vs 40 CBGS draws; 7 ring cameras as 7 image engines == the files
(PIL resize) per row; previous-sweep rows within the log, padded at log starts.
python zoo/av2_cbgs/check.py DATA_DIR (from prepare.py)"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report, tv  # noqa: E402

import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402
import reference_optimized as O  # noqa: E402
from prepare import CAMS  # noqa: E402

uri = sys.argv[1]
r = Report("av2_cbgs")
meta = json.load(open(os.path.join(uri, "av2_meta.json")))
cats, C = meta["cats"], len(meta["names"])
N = len(cats)
exp, epoch = R.expected_uses(cats, C)
pipe = L.pipeline(uri, cats, C, batch=4)
E = 40
v = pipe.plan.view(steps=E * epoch // 4)
rows = v.samples["row"]
f_uses = np.bincount(rows, minlength=N) / E
rng = np.random.RandomState(0)
c_uses = np.bincount(np.concatenate([R.sample_indices(cats, C, rng) for _ in range(E)]), minlength=N) / E
r.check("epoch length == CBGS's C x int(D / C)", abs(v.epoch_samples - epoch) <= 4, forebay=int(v.epoch_samples),
        cbgs=int(epoch))
r.check("mean uses per sample == CBGS's expected", np.abs(f_uses - exp).mean() < 0.15,
        mean_abs=float(np.abs(f_uses - exp).mean()), cbgs_draws_mean_abs=float(np.abs(c_uses - exp).mean()))
r.check("uses track CBGS's (correlation)", np.corrcoef(f_uses, c_uses)[0, 1] > 0.9,
        corr=float(np.corrcoef(f_uses, c_uses)[0, 1]))


def class_share(uses):
    h = np.zeros(C)
    for i, u in enumerate(uses):
        for c in set(cats[i]):
            h[c] += u
    return h / h.sum()


t = tv(class_share(f_uses), class_share(c_uses))
r.check("class occurrence in the sampled set (TV vs CBGS)", t < 0.02, tv=t,
        rarest_share_forebay=float(class_share(f_uses).min()), rarest_share_raw=float(class_share(np.ones(N)).min()))

# Cameras and sweeps.
from PIL import Image  # noqa: E402

import zipfile  # noqa: E402

import pyarrow as pa  # noqa: E402
import pyarrow.ipc as ipc  # noqa: E402

import forebay  # noqa: E402
from forebay.priming import prime_for  # noqa: E402
from forebay.tools._manifest import read_rows  # noqa: E402

mrows = read_rows(os.path.join(uri, "_forebay"), None)
objs = ipc.open_file(pa.py_buffer(zipfile.ZipFile(forebay.Dataset(uri).manifest_path()).read("objects.arrow"))).read_all()
opaths = objs.column(objs.column_names[0]).to_pylist()
attrs = forebay.attributes(forebay.Dataset(uri))
logs = np.asarray(attrs["log"])
# (the stored int64 times: attrs.values holds them as float64, which rounds nanoseconds)
row_of = {(int(lg), int(t)): i for i, (lg, t) in enumerate(zip(logs, np.asarray(attrs.stored["timestamp_ns"])))}


def check_batches(p, name):
    """The cameras and sweeps of `p`'s first batches against the files; `p` reads the dataset or a primed copy."""
    source = np.asarray(forebay.source_rows(p))
    it = iter(p.to_torch("cuda:0"))
    diffs, sweeps_ok, padded = [], True, 0
    for k, (_, b) in enumerate(it):
        rws = source[np.asarray(b["row"])]
        for c in CAMS:
            for j, row in enumerate(rws):
                p_ = opaths[int(np.asarray(mrows[f"{c}_object"])[row])]
                p_ = p_ if os.path.isabs(p_) else "/" + p_
                ref = np.asarray(Image.open(p_).convert("RGB").resize((512, 256), Image.BILINEAR)).astype(np.float32)
                diffs.append(np.abs(b[c][j].permute(1, 2, 0).cpu().numpy().astype(np.float32) - ref).mean())
        ts, pad = b["timestamp_ns"].cpu().numpy(), b[forebay.keys.is_pad_of("timestamp_ns")].cpu().numpy()
        for j, row in enumerate(rws):
            sw = np.asarray([row_of.get((int(logs[row]), int(t)), -1) for t in ts[j]])  # the sweeps' rows
            sweeps_ok &= bool((sw >= 0).all()) and sw[-1] == row
            q = row + np.arange(-5, 1)
            valid = (q >= 0) & (logs[np.clip(q, 0, N - 1)] == logs[row])
            sweeps_ok &= bool((pad[j] == ~valid).all()) and bool((sw[valid] == q[valid]).all())
            padded += int(pad[j].any())
        if k == 10:
            break
    it.close()
    r.check(f"{name}: 7 ring cameras (7 image engines) == the files at the row (PIL bilinear), mean abs uint8",
            np.mean(diffs) < 3, mean=float(np.mean(diffs)), worst=float(max(diffs)))
    r.check(f"{name}: previous sweeps: rows of the same log, the current last, padded at log starts", bool(sweeps_ok),
            samples_padded=padded)


check_batches(pipe, "as-is")
with tempfile.TemporaryDirectory() as tmp:
    check_batches(prime_for(pipe, tmp, codec=forebay.Codec.JPEG).pipeline, "primed")
# The optimized torch loader: the same images as the files' (at the tolerance above), the same sweeps.
from _bench import source_paths  # noqa: E402

_paths = {c: source_paths(uri, column=c) for c in CAMS}
_shapes = {c: Image.open(p[0]).size[::-1] for c, p in _paths.items()}
_rows, _d, _sw = np.linspace(0, N - 1, 24).astype(int), [], True
_ds = O.MultiView(_paths, _shapes, logs, _rows, (256, 512))
for i, row in enumerate(_rows):
    ims, sw = _ds[i]
    for c, im in zip(CAMS, ims.numpy()):
        want = np.asarray(Image.open(_paths[c][row]).convert("RGB").resize((512, 256), Image.BILINEAR)).astype(np.float32)
        _d.append(np.abs(im[..., ::-1] - want).mean())
    q = row + np.arange(-5, 1)
    ok = (q >= 0) & (logs[np.clip(q, 0, N - 1)] == logs[row])
    _sw &= bool((sw.numpy() == np.where(ok, q, row)).all())
r.check("optimized torch: 7 ring cameras == the files at the row (PIL bilinear), mean abs uint8", np.mean(_d) < 3,
        mean=float(np.mean(_d)), worst=float(max(_d)), decoded_at=str(_ds.scale))
r.check("optimized torch: previous sweeps == mmdet3d path's", _sw)
r.gap("mmdet3d draws the CBGS list once and reuses it every epoch; forebay rounds expected uses per epoch "
      "(same expectation, fresh draws)")
r.gap("sweep point clouds: forebay gathers the sweeps' lidar times; reading / ego-motion-compensating the lidar feather "
      "files (LoadPointsFromMultiSweeps) is not a forebay op (a .python() stage)")
r.gap("mmdet3d uses fewer sweeps at a log start (no padding); forebay repeats the first with *_is_pad")
r.done()
