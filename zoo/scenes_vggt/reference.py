"""VGGT's training loader, run as it is: the samplers, crops, colour changes and 3D points of facebookresearch/vggt with
training/config/default.yaml's settings, imported from a clone at VGGT_DIR (under the VGGT License: forebay's repository
holds none of its code). VGGT ships dataset classes for Co3D and Virtual KITTI; `WildRGBD` is the same for WildRGB-D.

    git clone https://github.com/facebookresearch/vggt VGGT_DIR
    git -C VGGT_DIR checkout a288dd0f14786c93483e45524328726ab7b1b4ce

Upstream (README.md links each line, and says where this differs):
https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce
"""
import importlib
import os
import sys
import types

import numpy as np

WIDTH, PATCH, FRAMES, MAX_IMAGES, ASPECTS = 518, 14, (2, 24), 48, (0.33, 1.0)
KEYS = ("images", "depths", "intrinsics", "extrinsics", "cam_points", "world_points", "point_masks")


class Config(dict):
    """A dictionary whose keys are attributes too, as OmegaConf's."""

    __getattr__ = dict.__getitem__


def common(width=WIDTH):
    """training/config/default_dataset.yaml's `common_config` for training, at default.yaml's image size."""
    jitter = Config(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1, p=0.9)
    augs = Config(cojitter=True, cojitter_ratio=0.3, scales=[0.8, 1.2], aspects=list(ASPECTS), color_jitter=jitter,
                  gray_scale=True, gau_blur=False)
    return Config(fix_img_num=-1, fix_aspect_ratio=1.0, load_track=False, track_num=1024, training=True,
                  inside_random=True, img_size=width, patch_size=PATCH, rescale=True, rescale_aug=True,
                  landscape_check=False, debug=False, get_nearby=True, load_depth=True, img_nums=list(FRAMES),
                  allow_duplicate_img=True, repeat_batch=False, augs=augs)


def use(clone):
    """Make the clone's `data` and `vggt` packages importable."""
    for p in (clone, os.path.join(clone, "training")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import hydra.utils  # noqa: F401
    except ImportError:  # upstream uses one function of it: import a class by its name and call it
        def instantiate(config, *args, _recursive_=True, **kw):
            module, name = config["_target_"].rsplit(".", 1)
            given = {k: v for k, v in config.items() if k != "_target_"}
            return getattr(importlib.import_module(module), name)(*args, **given, **kw)

        utils = types.ModuleType("hydra.utils")
        utils.instantiate = instantiate
        sys.modules["hydra"], sys.modules["hydra.utils"] = types.ModuleType("hydra"), utils


def wildrgbd(common_conf, scenes, length=100000):
    """A dataset of WildRGB-D scenes on upstream's BaseDataset, made as its Co3D class is."""
    import cv2
    from data.base_dataset import BaseDataset
    from data.dataset_util import read_image_cv2, threshold_depth_map

    from prepare import cameras

    class WildRGBD(BaseDataset):
        def __init__(self):
            super().__init__(common_conf=common_conf)
            self.training, self.len_train = common_conf.training, length
            self.scenes = [(d, *cameras(d)) for d in (os.path.join(scenes, s) for s in sorted(os.listdir(scenes)))]

        def get_data(self, seq_index=None, img_per_seq=None, aspect_ratio=1.0, **_):
            path, frames, extrinsics, K = self.scenes[seq_index % len(self.scenes)]
            ids = np.random.choice(len(frames), img_per_seq, replace=common_conf.allow_duplicate_img)
            shape = self.get_target_shape(aspect_ratio)
            out = []
            for i in ids:
                name = f"{frames[i]:05d}.png"
                image = read_image_cv2(os.path.join(path, "rgb", name))
                depth = cv2.imread(os.path.join(path, "depth", name), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
                depth = threshold_depth_map(depth, min_percentile=-1, max_percentile=98)
                out.append(self.process_one_image(image, depth, extrinsics[i], K, np.array(image.shape[:2]), shape,
                                                  filepath=name))
            fields = ("images", "depths", "extrinsics", "intrinsics", "world_points", "cam_points", "point_masks")
            return {"seq_name": f"wildrgbd_{os.path.basename(path)}", "ids": ids, "frame_num": len(ids),
                    **{k: [o[j] for o in out] for j, k in enumerate(fields)}}

    return WildRGBD()


def dynamic(scenes, workers=8, seed=42, width=WIDTH):
    """Upstream's DynamicTorchDataset over the scenes, as training/config/default.yaml builds it."""
    import torch.distributed as dist
    from data.dynamic_dataloader import DynamicTorchDataset

    if not dist.is_initialized():  # its sampler and worker seeds ask for the rank
        os.environ.setdefault("RANK", "0")
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    dataset = Config(_target_="data.composed_dataset.ComposedDataset",
                     dataset_configs=[Config(_target_="reference.wildrgbd", scenes=scenes)])
    return DynamicTorchDataset(dataset=dataset, common_config=common(width), num_workers=workers, shuffle=True,
                               pin_memory=False, seed=seed, max_img_per_gpu=MAX_IMAGES)


def loader(scenes, workers, prefetch, seed=42, width=WIDTH):
    import torch

    dl = dynamic(scenes, workers, seed, width).get_loader(0)
    if prefetch == dl.prefetch_factor:
        return dl
    return torch.utils.data.DataLoader(dl.dataset, num_workers=workers, batch_sampler=dl.batch_sampler,
                                       worker_init_fn=dl.worker_init_fn, prefetch_factor=prefetch)
