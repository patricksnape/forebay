"""The AVA-256 decoder input as fast as torch and ordinary libraries make it: the official loader's arrays that the
bench delivers, from the same files. Each worker keeps its zips open and reads the mesh with one `np.frombuffer`;
the images decode with pillow-avif at one thread per worker and travel as uint8; the per-sample algebra runs on the
GPU, batched."""
import io
import json
import os
import zipfile

import numpy as np
import torch
from PIL import Image


def _one_avif_thread(_worker=None):
    import PIL.AvifImagePlugin
    import pillow_avif.AvifImagePlugin

    PIL.AvifImagePlugin.DEFAULT_MAX_THREADS = pillow_avif.AvifImagePlugin.DEFAULT_MAX_THREADS = 1


class Samples(torch.utils.data.Dataset):
    """`samples`: (frame, camera) pairs; `size`: the images' (width, height)."""

    def __init__(self, capture_dir, samples, cameras, size):
        self.dir, self.samples, self.size = capture_dir, samples, size
        self.camera = {c: i for i, c in enumerate(cameras)}
        self.zips = {}

    def __len__(self):
        return len(self.samples)

    def read(self, archive, member):
        if archive not in self.zips:
            self.zips[archive] = zipfile.ZipFile(os.path.join(self.dir, archive))
        return self.zips[archive].read(member)

    def __getitem__(self, i):
        frame, cam = self.samples[i]
        f = f"{int(frame):06d}"
        img = Image.open(io.BytesIO(self.read(f"image/cam{cam}.zip", f"cam{cam}/{f}.avif")))
        if img.size != self.size:
            img = img.resize(self.size)
        tex = Image.open(io.BytesIO(self.read("uv_image/color.zip", f"color/{f}.avif")))
        ply = self.read("kinematic_tracking/registration_vertices.zip", f"{f}.ply")
        head = ply.index(b"end_header\n") + len(b"end_header\n")
        n = int(ply[:head].split(b"element vertex ")[1].split()[0])  # (x, y, z as little-endian float32)
        verts = np.frombuffer(ply, "<f4", 3 * n, head).reshape(n, 3)
        pose = np.array(self.read("head_pose/head_pose.zip", f"{f}.txt").split(), np.float32).reshape(-1, 4)[:3]
        return (torch.from_numpy(np.array(img)), torch.from_numpy(np.array(tex)), torch.from_numpy(verts.copy()),
                torch.from_numpy(pose), self.camera[cam], int(frame))


def loader(official, capture_dir, batch, workers, prefetch):
    """Batches on the GPU. `official`: reference.dataset(...), for the sample list and the capture's constants."""
    o = official.official
    ds = Samples(capture_dir, official.samples, o.cameras, (o.width, o.height))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True,
                                     drop_last=True, prefetch_factor=prefetch, persistent_workers=True,
                                     worker_init_fn=_one_avif_thread, multiprocessing_context="fork")
    rot, pos, focal, princpt = (torch.as_tensor(np.stack([d[c] for c in o.cameras]), dtype=torch.float32).cuda()
                                for d in (o.camrot, o.campos, o.focal, o.princpt))
    texmean, vertmean = (torch.as_tensor(np.asarray(a), dtype=torch.float32).cuda() for a in (o.texmean, o.vertmean))
    texstd, vertstd = float(o.texstd), float(o.vertstd)
    while True:
        for b in dl:
            img, tex, verts, pose, cam = (x.cuda(non_blocking=True) for x in b[:5])
            turn = pose[:, :, :3].transpose(1, 2)  # (into the head's coordinates)
            yield dict(image=img.permute(0, 3, 1, 2).contiguous().float(),
                       avgtex=(tex.permute(0, 3, 1, 2).contiguous().float() - texmean) / texstd,
                       verts=(verts - vertmean) / vertstd, headpose=pose,
                       camrot=(turn @ rot[cam].transpose(1, 2)).transpose(1, 2),
                       campos=(turn @ (pos[cam] - pose[:, :, 3])[..., None])[..., 0], focal=focal[cam],
                       princpt=princpt[cam], camera=cam, frame=b[5])
