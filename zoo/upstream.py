"""Where each entry's "upstream default" loader comes from: the project at one commit, the lines that set what the
loader does, and how our copy differs. The "Upstream" section of each README and example page is written from this.

    python zoo/upstream.py --write     # rewrite those sections
    python zoo/upstream.py --verify    # fetch every link's file from GitHub and compare its first line
"""
from __future__ import annotations

import os
import re
import sys
import urllib.request
from typing import NamedTuple

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "docs", "examples")


class Link(NamedTuple):
    what: str
    path: str
    first: int
    last: int
    text: str  #: how the first line starts, stripped


class Upstream(NamedTuple):
    repo: str
    sha: str
    release: str
    runs: str  #: the project's own code, or a port of it
    defaults: str  #: the machine settings upstream sets
    links: list[Link]
    differs: list[str]
    also: list[tuple[str, str, list[Link]]] = []


# fmt: off
ENTRIES: dict[str, Upstream] = {
    "ava256": Upstream(
        "facebookresearch/ava-256", "a9d2fbe85c2139d1c072212287b484309f3460e7",
        release="commit of 2025-06-17, the current head; no releases",
        runs="its dataset class, imported from a clone",
        defaults="4 workers, batches of 4, `prefetch_factor` 2 (torch's default)",
        links=[
            Link("dataset, `__getitem__`", "data/ava_dataset.py", 337, 338,
                 "def __getitem__(self, idx: int) -> Optional[Dict[str, Union["),
            Link("per-sample load, AVIF decode", "data/ava_dataset.py", 259, 335,
                 "def fetch_data_from_disk(self, frame_id: str, camera_id: str"),
            Link("collate", "data/ava_dataset.py", 48, 52,
                 "def none_collate_fn(items: List[T]) -> Optional[torch.Tensor"),
            Link("`DataLoader`", "ddp-train.py", 136, 144,
                 "dataloader = torch.utils.data.DataLoader("),
            Link("batch size and workers", "configs/config.yaml", 13, 16,
                 "downsample: 8                                 # image downsa"),
        ],
        differs=[
            "batches of 16, pinned, shuffled by the `DataLoader` where upstream uses a `DistributedSampler`",
            "the samples are the capture's frames and cameras that exist; upstream drops the missing ones in its collate",
        ]),
    "av2_cbgs": Upstream(
        "open-mmlab/mmdetection3d", "fe25f7a51d36e3702f961e198894580d83c4387b",
        release="v1.4.0",
        runs="a port: mmdetection3d needs compiled CUDA extensions",
        defaults="4 workers, persistent; batches of 4 for each GPU",
        links=[
            Link("CBGS sampling", "mmdet3d/datasets/dataset_wrappers.py", 64, 98,
                 "def _get_sample_indices(self, dataset: BaseDataset) -> List["),
            Link("image loading", "mmdet3d/datasets/transforms/loading.py", 19, 218,
                 "class LoadMultiViewImageFromFiles(BaseTransform):"),
            Link("previous sweeps", "mmdet3d/datasets/transforms/loading.py", 316, 457,
                 "class LoadPointsFromMultiSweeps(BaseTransform):"),
            Link("BGR to RGB and normalisation, on the GPU", "mmdet3d/models/data_preprocessors/data_preprocessor.py", 227, 300,
                 "def collate_data(self, data: dict) -> dict:"),
            Link("`DataLoader` settings with `CBGSDataset`", "configs/centerpoint/centerpoint_voxel01_second_secfpn_8xb4-cyclic-20e_nus-3d.py", 134, 154,
                 "train_dataloader = dict("),
        ],
        differs=[
            "Argoverse 2 ring cameras in place of nuScenes; the sampling, the BGR images and the channel swap on the GPU are upstream's",
            "images are read by OpenCV, mmcv's default backend, and resized to 256 x 512 in the worker as uint8 (upstream resizes in each project's own transform)",
            "the previous sweeps are given as rows, not read as point clouds: Forebay's batch has none",
        ]),
    "medical_monai": Upstream(
        "Project-MONAI/tutorials", "6479351b47857b95d120a6ab6f204f27b095ccf5",
        release="commit of 2026-12-18, the current head; no releases. MONAI itself is the installed 1.6.2",
        runs="MONAI's transforms, `CacheDataset` and `DataLoader`, imported, in the tutorial's order",
        defaults="4 workers, batches of 2 volumes with 4 patches each",
        links=[
            Link("transforms", "3d_segmentation/spleen_segmentation_3d.ipynb", 275, 308,
                 "\"train_transforms = Compose(\\n\","),
            Link("cache and `DataLoader`", "3d_segmentation/spleen_segmentation_3d.ipynb", 409, 414,
                 "\"train_ds = CacheDataset(data=train_files, transform=train_t"),
            Link("the fast recipe's transforms (optimized torch)", "acceleration/fast_training_tutorial.ipynb", 290, 377,
                 "\"def transformations(fast=False, device=\\\"cuda:0\\\"):\\n\","),
            Link("the fast recipe's loader (optimized torch)", "acceleration/fast_training_tutorial.ipynb", 421, 431,
                 "\"        train_ds = CacheDataset(\\n\","),
        ],
        differs=[
            "no resampling, orientation or foreground crop: Forebay's volumes were written without them",
            "the workers persist: an epoch here is 4 batches, and restarting them would dominate",
            "the case 95 slices deep is zero-padded to 96, so that batches collate",
        ],
        also=[(
            "Project-MONAI/MONAI", "a85d75e11cdd9c6d6d13500dc7f3960dd07dd7d3", [
            Link("crop centres", "monai/transforms/utils.py", 641, 696,
                 "def generate_pos_neg_label_crop_centers("),
            Link("foreground and background voxels", "monai/transforms/utils.py", 447, 480,
                 "def map_binary_to_indices("),
        ])]),
    "flow_raft": Upstream(
        "princeton-vl/RAFT", "2888e15a51fa41140771d3f498ed8023cff098d1",
        release="commit of 2025-08-24, the current head; no releases",
        runs="its `FlowAugmentor`, from a copy of `augmentor.py`; the dataset and `DataLoader` are ports",
        defaults="4 workers, `pin_memory=False`, batches of 6 for Sintel",
        links=[
            Link("dataset, `__getitem__`", "core/datasets.py", 34, 43,
                 "def __getitem__(self, index):"),
            Link("augmentation", "core/utils/augmentor.py", 15, 120,
                 "class FlowAugmentor:"),
            Link(".flo reading", "core/utils/frame_utils.py", 12, 31,
                 "def readFlow(fn):"),
            Link("`DataLoader` and stage settings", "core/datasets.py", 199, 234,
                 "def fetch_dataloader(args, TRAIN_DS='C+T+K+S+H'):"),
        ],
        differs=[
            "Sintel's clean and final passes alone, without the FlyingThings, KITTI and HD1K mixture of its Sintel stage",
            "`pin_memory=True` and persistent workers: both only make it faster",
        ]),
    "landmarks_rwsa": Upstream(
        "ca-joe-yang/regression-without-softarg", "b391d21aae976fdeecbc22285aae8702faecd00e",
        release="commit of 2025-07-31, the current head; no releases",
        runs="its dataset and augmentation classes, imported from a clone",
        defaults="16 workers, `pin_memory=True`; they do not persist",
        links=[
            Link("dataset, `__getitem__`", "data/dataset.py", 259, 313,
                 "def __getitem__(self, index):"),
            Link("edge maps", "data/dataset.py", 118, 136,
                 "def _generate_edgemap(self, points, scale=0.25, thickness=1)"),
            Link("augmentation", "data/augmentation.py", 56, 74,
                 "def process(self, img, lmk, lmk_5pts=None, scale=1.0, center"),
            Link("heatmaps", "data/encoder_default.py", 21, 38,
                 "def generate_heatmap(self, points):"),
            Link("`DataLoader`", "data/base_datamodule.py", 53, 56,
                 "loader = DataLoader("),
            Link("workers", "configs/__init__.py", 12, 12,
                 "_C.DATA.NUM_WORKERS = 16"),
            Link("WFLW flips and contours", "data/data_WFLW/datamodule.py", 3, 45,
                 "class DataModuleWFLW(BaseDataModule):"),
        ],
        differs=[
            "without the edge-map labels, which Forebay's batch does not hold; the bench has an extra row with them",
            "one OpenCV thread for each worker, and persistent workers",
        ]),
    "image_cls_timm": Upstream(
        "huggingface/pytorch-image-models", "43b549bfe9d680bc94284cfd0b611152d18e97d7",
        release="v1.0.31, installed",
        runs="timm's `create_loader`, imported",
        defaults="4 workers (`train.py`), prefetcher on, uint8 batches normalised on the GPU, workers persist",
        links=[
            Link("training transforms", "timm/data/transforms_factory.py", 65, 270,
                 "def transforms_imagenet_train("),
            Link("uint8 collate", "timm/data/loader.py", 31, 67,
                 "def fast_collate(batch):"),
            Link("mixup collate", "timm/data/mixup.py", 229, 356,
                 "class FastCollateMixup(Mixup):"),
            Link("prefetcher: normalise and erase on the GPU", "timm/data/loader.py", 82, 180,
                 "class PrefetchLoader:"),
            Link("`DataLoader` and its defaults", "timm/data/loader.py", 223, 487,
                 "def create_loader("),
            Link("`train.py`'s workers", "train.py", 461, 462,
                 "group.add_argument('-j', '--workers', type=int, default=4, m"),
            Link("`train.py`'s call", "train.py", 1088, 1104,
                 "loader_train = create_loader("),
        ],
        differs=[
            "the augmentation settings are timm's published ones for ViT training, passed as arguments; `train.py`'s own defaults are lighter",
            "`pin_memory=True` and a tuned `prefetch_factor`, which `create_loader` has no argument for",
            "Posterize to 0 bits returns black: Pillow 10 and later raise where older versions did that, which stops a worker",
        ]),
    "ssl_dinov2": Upstream(
        "facebookresearch/dinov2", "7764ea0f912e53c92e82eb78a2a1631e92725fc8",
        release="commit of 2026-06-03; no releases",
        runs="its transform, mask generator, sampler, collate and `DataLoader`, imported from a clone",
        defaults="10 workers, batches of 64 images, `prefetch_factor` 2 (torch's default)",
        links=[
            Link("crops and colour changes", "dinov2/data/augmentations.py", 19, 118,
                 "class DataAugmentationDINO(object):"),
            Link("blur probability", "dinov2/data/transforms.py", 12, 21,
                 "class GaussianBlur(transforms.RandomApply):"),
            Link("block masks", "dinov2/data/masking.py", 11, 86, "class MaskingGenerator:"),
            Link("collate", "dinov2/data/collate.py", 10, 49, "def collate_data_and_cast("),
            Link("`DataLoader`", "dinov2/data/loaders.py", 176, 232, "def make_data_loader("),
            Link("crop, mask and loader settings", "dinov2/configs/ssl_default_config.yaml", 62, 67,
                 "batch_size_per_gpu: 64"),
        ],
        differs=[
            "the images are read by torchvision's `ImageFolder`; upstream's `ImageNet` class needs the file lists of that dataset",
        ]),
    "scenes_vggt": Upstream(
        "facebookresearch/vggt", "a288dd0f14786c93483e45524328726ab7b1b4ce",
        release="commit of 2026-05-18; no releases",
        runs="its samplers, dataset base class, crops, colour changes and `DataLoader`, imported from a clone",
        defaults="8 workers, at most 48 images a batch, `prefetch_factor` 2 (torch's default)",
        links=[
            Link("frames and aspect ratio of a step", "training/data/dynamic_dataloader.py", 94, 196,
                 "class DynamicBatchSampler(Sampler):"),
            Link("`DataLoader`", "training/data/dynamic_dataloader.py", 17, 91, "class DynamicTorchDataset(ABC):"),
            Link("crop, resize and 3D points of a frame", "training/data/base_dataset.py", 115, 235,
                 "def process_one_image("),
            Link("crop about the principal point", "training/data/dataset_util.py", 26, 158,
                 "def crop_image_depth_and_intrinsic_by_pp("),
            Link("depth percentile", "training/data/dataset_util.py", 261, 314, "def threshold_depth_map("),
            Link("colour changes", "training/data/augmentation.py", 11, 72, "def get_image_augmentation("),
            Link("colours shared by a scene", "training/data/composed_dataset.py", 123, 131,
                 "# --- Apply Color Augmentation (training mode only) ---"),
            Link("settings", "training/config/default_dataset.yaml", 13, 45,
                 "common_config:  # common config for evaluation"),
            Link("image size", "training/config/default.yaml", 5, 11, "img_size: 518"),
        ],
        differs=[
            "the scenes are WildRGB-D's, read by a dataset class of ours on upstream's `BaseDataset`; upstream ships classes for Co3D and Virtual KITTI",
            "`hydra.utils.instantiate` is a stand-in of ours when Hydra is not installed",
        ]),
    "metric_learning": Upstream(
        "KevinMusgrave/pytorch-metric-learning", "0e0a963a047c4c3e92c262d49f6ae41553338f8b",
        release="3.0.4, installed; 3.0.6 is current",
        runs="its sampler, imported",
        defaults="none (the project leaves the dataset and `DataLoader` to the user)",
        links=[
            Link("sampler", "src/pytorch_metric_learning/samplers/m_per_class_sampler.py", 10, 67,
                 "class MPerClassSampler(Sampler[list[int]]):"),
        ],
        differs=[
            "the images are torchvision's `ImageFolder` with RandomResizedCrop(224), a flip, ToTensor and Normalize, our choice of the usual ImageNet input",
        ]),
    "detection_lvis": Upstream(
        "facebookresearch/detectron2", "8b61e102e7708427e039ecd9691bf159f4d34e5d",
        release="commit of 2026-12-18, the current head; the last release, v0.6, is from 2021",
        runs="a port: detectron2 needs a compiled install",
        defaults="4 workers, batches of 16 images",
        links=[
            Link("repeat-factor sampling", "detectron2/data/samplers/distributed_sampler.py", 130, 251,
                 "class RepeatFactorTrainingSampler(Sampler):"),
            Link("dataset mapper", "detectron2/data/dataset_mapper.py", 144, 186,
                 "def __call__(self, dataset_dict):"),
            Link("image reading", "detectron2/data/detection_utils.py", 166, 186,
                 "def read_image(file_name, format=None):"),
            Link("resize (Pillow)", "detectron2/data/transforms/transform.py", 94, 147,
                 "class ResizeTransform(Transform):"),
            Link("batches by aspect ratio", "detectron2/data/common.py", 302, 339,
                 "class AspectRatioGroupedDataset(data.IterableDataset):"),
            Link("padding, on the GPU", "detectron2/modeling/meta_arch/rcnn.py", 223, 234,
                 "def preprocess_image(self, batched_inputs: List[Dict[str, to"),
            Link("`DataLoader`", "detectron2/data/build.py", 294, 389,
                 "def build_batch_data_loader("),
            Link("workers", "detectron2/config/defaults.py", 115, 119,
                 "_C.DATALOADER.NUM_WORKERS = 4"),
        ],
        differs=[
            "images only: the boxes and masks are not collated, in any row",
            "the sampler's epochs come from `reference.py`, which ports its repeat factors and aspect-ratio groups",
            "pinned batches",
        ]),
    "detection_yolo": Upstream(
        "ultralytics/ultralytics", "3a31e32f2e254a13f86ea274d6331e19d0cb4d47",
        release="v8.4.219, installed",
        runs="its dataset and dataloader builders, imported",
        defaults="8 workers (capped at the CPUs), `prefetch_factor` 4, `cache` off, workers persist",
        links=[
            Link("image loading and its cache", "ultralytics/data/base.py", 317, 376,
                 "def load_image("),
            Link("transforms", "ultralytics/data/augment.py", 2835, 2916,
                 "def v8_transforms(dataset, imgsz: int, hyp: IterableSimpleNa"),
            Link("Albumentations only if installed", "ultralytics/data/augment.py", 2104, 2198,
                 "class Albumentations(BaseTransform):"),
            Link("collate", "ultralytics/data/dataset.py", 457, 484,
                 "def collate_fn(batch: list[dict]) -> dict:"),
            Link("`DataLoader`", "ultralytics/data/build.py", 354, 394,
                 "def build_dataloader("),
            Link("cache and workers", "ultralytics/cfg/default.yaml", 19, 21,
                 "cache: False # (bool | str) cache images in RAM (True/'ram')"),
            Link("augmentation settings", "ultralytics/cfg/default.yaml", 117, 128,
                 "hsv_h: 0.015 # (float) HSV hue augmentation fraction"),
        ],
        differs=[
            "without Albumentations: a plain `pip install ultralytics` does not bring it, and it would add blur, gray and CLAHE at p = 0.01",
        ]),
    "faces_star": Upstream(
        "ZhenglinZhou/STAR", "9b125749b0d35766ed83d047036d1aa5e384984c",
        release="commit of 2024-06-06, the current head; no releases",
        runs="a port, because STAR reads single images and this entry reads clips",
        defaults="16 workers; they do not persist",
        links=[
            Link("dataset, `__getitem__`", "lib/dataset/alignmentDataset.py", 260, 316,
                 "def __getitem__(self, index):"),
            Link("image reading", "lib/dataset/alignmentDataset.py", 169, 190,
                 "def _load_image(self, image_path):"),
            Link("augmentation", "lib/dataset/augmentation.py", 9, 73,
                 "class Augmentation:"),
            Link("random similarity", "lib/dataset/augmentation.py", 138, 203,
                 "class GetRandomGeometryMatrix:"),
            Link("`DataLoader`", "lib/utility.py", 61, 97,
                 "def get_dataloader(config, data_type, world_rank=0, world_si"),
            Link("batch size, workers and augmentation settings", "conf/alignment.py", 43, 52,
                 "# batch_size & workers"),
        ],
        differs=[
            "8 consecutive 300VW frames under one draw, from frames stored as JPEG files",
            "STAR's flip, crop and random similarity, without its texture augmentation, heatmaps and edge maps: Forebay's batch has none",
            "pinned batches and persistent workers",
        ]),
    "sd_kohya": Upstream(
        "kohya-ss/sd-scripts", "88ff6b5391e89822d0463df8769591273d0d28b1",
        release="v0.13.1",
        runs="a port of its pure functions: the library imports diffusers and the model code",
        defaults="8 workers, capped at the CPUs; they do not persist, batches are not pinned",
        links=[
            Link("bucket choice", "library/dataset.py", 326, 386,
                 "def select_bucket(self, image_width, image_height):"),
            Link("buckets and their batches", "library/dataset.py", 737, 834,
                 "def make_buckets(self):"),
            Link("captions", "library/dataset.py", 626, 731,
                 "def process_caption(self, subset: BaseSubset, caption):"),
            Link("batches, `__getitem__`", "library/dataset.py", 1153, 1425,
                 "def __getitem__(self, index):"),
            Link("image reading (Pillow)", "library/utils.py", 188, 201,
                 "def load_image(image_path, alpha=False):"),
            Link("resize and crop", "library/utils.py", 224, 252,
                 "def trim_and_resize_if_required("),
            Link("resize filters", "library/utils.py", 274, 322,
                 "def resize_image("),
            Link("`DataLoader`", "train_network.py", 1309, 1316,
                 "train_dataloader = torch.utils.data.DataLoader("),
            Link("workers", "library/args.py", 347, 349,
                 "\"--max_data_loader_n_workers\","),
        ],
        differs=[
            "the captions are delivered as strings: tokenizing is left to the step, in every row",
            "latents are not cached: this entry measures the image path",
            "pinned batches; the bucket batches run on without a restart of the workers between epochs",
        ]),
    "clip_wds": Upstream(
        "mlfoundations/open_clip", "4cc208d3a44a2fb6d6435006a46f520d2ccc29b1",
        release="v4.2.2, installed",
        runs="open_clip's transform and tokenizer, imported, in a port of `get_wds_dataset`",
        defaults="4 workers, persistent",
        links=[
            Link("webdataset pipeline", "src/open_clip_train/data.py", 852, 1026,
                 "def get_wds_dataset("),
            Link("resampled shards", "src/open_clip_train/data.py", 595, 660,
                 "class ResampledShards2(IterableDataset):"),
            Link("`WebLoader`", "src/open_clip_train/data.py", 841, 845,
                 "dataloader = wds.WebLoader("),
            Link("image transform", "src/open_clip/transform.py", 375, 500,
                 "def image_transform("),
            Link("workers", "src/open_clip_train/params.py", 269, 270,
                 "\"--workers\", type=int, default=4, help=\"Number of dataloader"),
        ],
        differs=[
            "the shuffle buffer holds 1,000 samples, not 5,000, because the dataset has 5,000 in all",
            "webdataset's decode and map steps in the same order; webdataset 1.0.2, installed (its release has no tag: commit 0773837ecd298587fc89c4f944ef346ef1a6b619 sets that version)",
        ]),
    "lerobot_pusht": Upstream(
        "huggingface/lerobot", "b07adcc5e3ce42c26a248236dbb3571f84c28c43",
        release="a commit of the main branch after v0.7.1",
        runs="a port of its window and decode steps: the package needs its own environment",
        defaults="4 workers, `prefetch_factor` 4, persistent",
        links=[
            Link("a batch's items", "src/lerobot/datasets/dataset_reader.py", 480, 531,
                 "def get_items(self, indices: list[int]) -> list[dict]:"),
            Link("window rows and padding", "src/lerobot/datasets/dataset_reader.py", 298, 311,
                 "def _get_query_indices("),
            Link("decode backend choice", "src/lerobot/datasets/video_utils.py", 121, 169,
                 "def decode_video_frames("),
            Link("torchcodec decode, cached decoders", "src/lerobot/datasets/video_utils.py", 415, 477,
                 "def decode_video_frames_torchcodec("),
            Link("torchcodec dependency by platform", "pyproject.toml", 123, 125,
                 "\"torchcodec>=0.3.0,<0.18.0; (sys_platform == 'linux' and (pl"),
            Link("`DataLoader`", "src/lerobot/scripts/lerobot_train.py", 453, 478,
                 "dataloader = torch.utils.data.DataLoader("),
            Link("float conversion on the GPU", "src/lerobot/scripts/lerobot_train.py", 176, 176,
                 "batch[cam_key] = batch[cam_key].to(dtype=torch.float32) / 25"),
            Link("workers and prefetch", "src/lerobot/configs/train.py", 148, 151,
                 "num_workers: int = 4"),
        ],
        differs=[
            "video decoding is torchcodec with cached decoders and approximate seeks: LeRobot's default where torchcodec has wheels (x86-64 and ARM Linux, Apple silicon, Windows), and what runs here; elsewhere it falls back to PyAV",
            "the table is read into NumPy arrays, where LeRobot reads each batch from a Hugging Face dataset: faster than upstream",
        ]),
    "mnist_from_loader": Upstream(
        "pytorch/examples", "acc295dc7b90714f1bf47f06004fc19a7fe235c4",
        release="commit of 2025-09-01, the current head; no releases",
        runs="torchvision's dataset and the example's transforms and settings",
        defaults="1 worker, persistent, `pin_memory=True`, batches of 64",
        links=[
            Link("transforms, dataset and `DataLoader`", "mnist/main.py", 116, 124,
                 "transform=transforms.Compose(["),
            Link("workers and pinning", "mnist/main.py", 109, 112,
                 "accel_kwargs = {'num_workers': 1,"),
        ],
        differs=[
        ]),
    "cinic10_lance": Upstream(
        "lancedb/lance-deeplearning-recipes", "27ddd608177205cc6f6fc9302f38b2d9df6dd56c",
        release="commit of 2025-06-09, the current head; no releases",
        runs="the notebook's dataset class, copied",
        defaults="no workers, batches of 64",
        links=[
            Link("dataset, `__getitem__`", "examples/image-classification/image-classification.ipynb", 337, 358,
                 "\"class CustomImageDataset(data.Dataset):\\n\","),
            Link("transforms", "examples/image-classification/image-classification.ipynb", 268, 273,
                 "\"transform_train = transforms.Compose([\\n\","),
            Link("`DataLoader`", "examples/image-classification/image-classification.ipynb", 507, 507,
                 "\"lance_train_loader = torch.utils.data.DataLoader(lance_trai"),
        ],
        differs=[
            "`pin_memory=True`, and persistent workers where the sweep picks any",
        ]),
    "flickr8k_clip": Upstream(
        "lancedb/lance-deeplearning-recipes", "27ddd608177205cc6f6fc9302f38b2d9df6dd56c",
        release="commit of 2025-06-09, the current head; no releases",
        runs="the notebook's functions and dataset class, copied",
        defaults="no workers, batches of 32, not shuffled",
        links=[
            Link("image and caption reads", "examples/clip-training/clip-training.ipynb", 138, 149,
                 "\"def load_image(ds, idx):\\n\","),
            Link("dataset, `__getitem__`", "examples/clip-training/clip-training.ipynb", 188, 220,
                 "\"class CLIPLanceDataset(Dataset):\\n\","),
            Link("transforms", "examples/clip-training/clip-training.ipynb", 160, 164,
                 "\"train_augments = transforms.Compose(\\n\","),
            Link("`DataLoader`", "examples/clip-training/clip-training.ipynb", 393, 398,
                 "\"dataloader = DataLoader(\\n\","),
        ],
        differs=[
            "`pin_memory=True`, and persistent workers where the sweep picks any",
        ]),
    "lm_nanogpt": Upstream(
        "karpathy/nanoGPT", "3adf61e154c3fe3fca428ad6bc3818b27a3b8291",
        release="commit of 2025-11-12, the current head; no releases",
        runs="`get_batch`, copied, with its globals as arguments",
        defaults="no workers (the training process makes each batch)",
        links=[
            Link("`get_batch`", "train.py", 116, 131,
                 "def get_batch(split):"),
            Link("batch and block size", "train.py", 49, 50,
                 "batch_size = 12 # if gradient_accumulation_steps > 1, this i"),
        ],
        differs=[
        ]),
    "lm_megatron": Upstream(
        "NVIDIA/Megatron-LM", "f7aa73b2d9cdda75421be7067d221a5cb90e0f43",
        release="core_v0.20.1, installed",
        runs="Megatron-Core's dataset builder, imported",
        defaults="2 workers, persistent, `pin_memory=True`",
        links=[
            Link("dataset, `__getitem__`", "megatron/core/datasets/gpt_dataset.py", 265, 386,
                 "def __getitem__(self, idx: Optional[int]) -> Dict[str, torch"),
            Link("masks and positions", "megatron/core/datasets/gpt_dataset.py", 800, 874,
                 "def _get_ltor_masks_and_position_ids("),
            Link("`DataLoader`", "megatron/training/datasets/data_samplers.py", 125, 134,
                 "return torch.utils.data.DataLoader("),
            Link("workers", "megatron/training/arguments.py", 3314, 3315,
                 "group.add_argument('--num-workers', type=int, default=2,"),
        ],
        differs=[
            "consecutive samples of the shuffled index, as its sampler gives one rank",
        ]),
    "asr_lhotse": Upstream(
        "lhotse-speech/lhotse", "d72ceb0ed13ef61e9bccef8daba6992688387e4c",
        release="v1.33.0, installed",
        runs="Lhotse's sampler and audio collate, imported",
        defaults="none (the `DataLoader` is the user's)",
        links=[
            Link("sampler", "lhotse/dataset/sampling/dynamic_bucketing.py", 40, 429,
                 "class DynamicBucketingSampler(CutSampler):"),
            Link("duration bins", "lhotse/dataset/sampling/dynamic_bucketing.py", 432, 473,
                 "def estimate_duration_buckets("),
            Link("audio collate", "lhotse/dataset/collation.py", 148, 250,
                 "def collate_audio("),
            Link("audio backend choice", "lhotse/audio/backend.py", 119, 193,
                 "def get_default_audio_backend() -> \"AudioBackend\":"),
        ],
        differs=[
            "the duration bins are estimated once, not at every epoch",
            "audio is read by the backend Lhotse picks for the installed libraries",
        ]),
    "video_multiview": Upstream(
        "open-mmlab/mmaction2", "a5a167dff2399e2d182a60332325f9c0d4663517",
        release="commit of 2026-03-18, the current head; the last release, v1.2.0, is from 2023",
        runs="a port of the test pipeline: mmaction2 needs mmcv's compiled build",
        defaults="8 workers, persistent, batches of 1 video",
        links=[
            Link("frame sampling", "mmaction/datasets/transforms/loading.py", 275, 314,
                 "def _get_test_clips(self, num_frames: int,"),
            Link("decode", "mmaction/datasets/transforms/loading.py", 1170, 1250,
                 "class DecordDecode(BaseTransform):"),
            Link("resize", "mmaction/datasets/transforms/processing.py", 598, 727,
                 "class Resize(BaseTransform):"),
            Link("three crops", "mmaction/datasets/transforms/processing.py", 1136, 1205,
                 "class ThreeCrop(BaseTransform):"),
            Link("test pipeline and `DataLoader` settings", "configs/recognition/videomae/vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400.py", 33, 58,
                 "test_pipeline = ["),
        ],
        differs=[
            "one OpenCV thread and one decord thread for each worker, decord's default in mmaction2",
            "uint8 views: the normalisation is on the GPU upstream (`ActionDataPreprocessor`) and is left out of every row",
        ]),
    "sft_trl": Upstream(
        "huggingface/trl", "dd872e1bc0a1adae06d3629913d112ba23f679e2",
        release="v1.20.0, installed",
        runs="`SFTTrainer`'s own dataset, collator and `DataLoader`, imported",
        defaults="no workers (`dataloader_num_workers=0`), `pin_memory=True`",
        links=[
            Link("collator", "trl/trainer/sft_trainer.py", 93, 270,
                 "class DataCollatorForLanguageModeling(DataCollatorMixin):"),
            Link("tokenizing and packing", "trl/trainer/sft_trainer.py", 1349, 1607,
                 "def _prepare_dataset("),
            Link("best-fit packing", "trl/data_utils.py", 730, 817,
                 "def _pack_bfd("),
        ],
        differs=[
            "persistent workers where the sweep picks any",
        ]),
    "vlm_llamafactory": Upstream(
        "hiyouga/LLaMA-Factory", "6f0ec85c4aca070985c00aaf9f4984f6d84bc759",
        release="commit of 2026-12-11",
        runs="its argument parser, `get_dataset` and collator, imported from a clone",
        defaults="4 workers and batches of 1, accumulated 8 times, in its Qwen-VL example",
        links=[
            Link("tokenizing", "src/llamafactory/data/processor/supervised.py", 51, 113,
                 "class SupervisedDatasetProcessor(DatasetProcessor):"),
            Link("image size limits", "src/llamafactory/data/mm_plugin.py", 219, 236,
                 "def _preprocess_image("),
            Link("collator: images, positions", "src/llamafactory/data/collator.py", 340, 503,
                 "def __call__(self, features: list[dict[str, Any]])"),
            Link("dataset and collator set up", "src/llamafactory/train/sft/workflow.py", 49, 72,
                 "tokenizer_module = load_tokenizer(model_args)"),
            Link("example settings", "examples/train_lora/qwen3vl_lora_sft.yaml", 1, 36,
                 "### model"),
        ],
        differs=[
            "batches of 8 conversations, where the example accumulates 8 batches of 1",
            "`image_max_pixels` is LlamaFactory's default, 768 x 768; the example lowers it to 262,144",
            "the model is made without weights: the collator needs only its position function",
            "persistent workers",
        ]),
    "t2v_wan": Upstream(
        "kohya-ss/musubi-tuner", "f8a1b03794a49239a3539015075f5123d6c07d66",
        release="v0.3.6",
        runs="its decode, resize and bucket functions, imported from a clone",
        defaults="as many threads as CPUs less one, in one process",
        links=[
            Link("video decode", "src/musubi_tuner/dataset/media_utils.py", 282, 415,
                 "def load_video("),
            Link("resize to the bucket", "src/musubi_tuner/dataset/media_utils.py", 104, 140,
                 "def resize_image_to_bucket(image: Union[Image.Image, np.ndar"),
            Link("buckets", "src/musubi_tuner/dataset/bucket.py", 41, 112,
                 "class BucketSelector:"),
            Link("the cache step's loader threads", "src/musubi_tuner/dataset/image_video_dataset.py", 445, 598,
                 "def retrieve_latent_cache_batches(self, num_workers: int, sk"),
            Link("workers", "src/musubi_tuner/cache_latents.py", 300, 300,
                 "num_workers = args.num_workers if args.num_workers is not No"),
        ],
        differs=[
            "torch `DataLoader` workers call the functions, where musubi's cache step calls them from threads",
            "batches of one: musubi forms its batches from the cache that this step writes",
        ]),
    "s2v_talkverse": Upstream(
        "snap-research/TalkVerse", "3607ff253f01fdbe73b56fcf6dba56612384ed89",
        release="commit of 2026-01-30, the current head; no releases",
        runs="its dataset class, loaded from a clone",
        defaults="2 workers",
        links=[
            Link("dataset, `__getitem__`", "wan/src/dataset_resolution_bins.py", 186, 417,
                 "def __getitem__(self, data_id):"),
            Link("resize and crop", "wan/src/dataset_resolution_bins.py", 175, 183,
                 "def crop_and_resize(self, image, target_height, target_width"),
            Link("`DataLoader`", "train_s2v_5b.py", 919, 926,
                 "dataloader = torch.utils.data.DataLoader("),
            Link("workers", "scripts/train_s2v_5b_ddp.sh", 187, 187,
                 "--num_workers 2 \\"),
        ],
        differs=[
            "no distributed sampler: one GPU",
        ]),
    "geo_torchgeo": Upstream(
        "microsoft/torchgeo", "eca22d8c75f60429e90cde1d35a985a404a5b17d",
        release="commit of 2026-12-28 after v0.10.1",
        runs="a self-contained port of multi-band uint16 raster chipping, HFlip and raw-DN normalization",
        defaults="4 workers, `prefetch_factor` 2",
        links=[
            Link("multi-band raster dataset", "torchgeo/datasets/geo.py", 339, 410,
                 "class RasterDataset(GeoDataset):"),
            Link("random chip sampler", "torchgeo/samplers/single.py", 89, 145,
                 "class RandomGeoSampler(GeoSampler):"),
        ],
        differs=[
            "synthetic 4-band uint16 TIFF tiles + uint8 land-cover masks generated by `prepare.py` (no GDAL/rasterio CRS index)",
            "crops are uniform pixel windows via `tifffile` / PIL rather than CRS bounding boxes",
        ]),
    "weather_zarr": Upstream(
        "google-research/weatherbench2", "87a0abd2c86cf54471757d9b23e1a53a282f2861",
        release="commit of 2026-11-17 after v0.2.0",
        runs="a self-contained Zarr v3 temporal-window loader over an ERA5-shaped `[T, C, H, W]` array",
        defaults="4 workers, `prefetch_factor` 2",
        links=[
            Link("dataset configuration", "weatherbench2/config.py", 74, 96,
                 "class Data:"),
            Link("Zarr dataset loading", "weatherbench2/evaluation.py", 117, 125,
                 "obs = xr.open_zarr(obs_path, chunks='auto' if (use_dask or by_init) else None)"),
        ],
        differs=[
            "synthetic `(256, 8, 181, 360)` float32 Zarr v3 store (`bytes` + `zstd`) generated by `prepare.py`",
            "reads directly with `zarr` (upstream) or `zstandard` + 16-chunk LRU cache (optimized torch) rather than `xarray`",
        ]),
    "pc_pointcept": Upstream(
        "Pointcept/Pointcept", "77f87abe69bf098ebccf3e9b08400963954af6ac",
        release="commit of 2026-11-03 after v1.7.0",
        runs="a self-contained binary PLY reader and ragged point-cloud collator with cumulative offsets",
        defaults="4 workers, `prefetch_factor` 2",
        links=[
            Link("dataset base class", "pointcept/datasets/defaults.py", 34, 120,
                 "class DefaultDataset(Dataset):"),
            Link("ragged point-cloud collate", "pointcept/datasets/utils.py", 19, 75,
                 "def collate_fn(batch):"),
            Link("point collate with offsets", "pointcept/datasets/utils.py", 208, 250,
                 "def point_collate_fn(batch, mix_prob=0):"),
        ],
        differs=[
            "synthetic variable-length binary little-endian PLY clouds (`x, y, z, intensity`) generated by `prepare.py`",
            "delivers raw XYZ, intensity and offsets without Pointcept's voxelization transforms",
        ]),
    "track_cotracker": Upstream(
        "facebookresearch/co-tracker", "82e02e8029753ad4ef13cf06be7f4fc5facdda4d",
        release="commit of 2025-01-21; no releases",
        runs="a self-contained PyAV clip decoder paired with dense `[T, N, 2]` point tracks and visibility",
        defaults="4 workers, `prefetch_factor` 2",
        links=[
            Link("dataset and trajectory sampling", "cotracker/datasets/kubric_movif_dataset.py", 20, 120,
                 "class CoTrackerDataset(torch.utils.data.Dataset):"),
            Link("training batch collation", "cotracker/datasets/utils.py", 57, 90,
                 "def collate_fn_train(batch):"),
        ],
        differs=[
            "synthetic H.264 clips with moving bright markers and exact `[T, 64, 2]` tracks + visibility generated by `prepare.py`",
            "only coherent `HFlip(0.5)` is applied so every visible tracked point can be checked against its marker pixel",
        ]),
    "video_sam2": Upstream(
        "facebookresearch/sam2", "2b90b9f5ceec907a1c18123530e92e794ad901a4",
        release="commit of 2024-12-16; no releases",
        runs="a self-contained PyAV video clip + per-frame masklet + centroid prompt loader",
        defaults="4 workers, `prefetch_factor` 2",
        links=[
            Link("video object segmentation dataset", "training/dataset/vos_dataset.py", 27, 137,
                 "class VOSDataset(VisionDataset):"),
            Link("raw video and masklet interface", "training/dataset/vos_raw_dataset.py", 48, 90,
                 "class VOSRawDataset:"),
        ],
        differs=[
            "synthetic H.264 clips with moving circles and aligned binary masklets generated by `prepare.py`",
            "samples one centroid prompt point per frame on the GPU after coherent `HFlip(0.5)`",
        ]),
    "wm_action_video": Upstream(
        "facebookresearch/nwm", "3f6cd8e70d6f2d1e2b9684acff510710135f0f41",
        release="commit of 2025-08-13; no releases",
        runs="a self-contained PyAV episode decoder with context frames, future goal frame and clamped action chunk",
        defaults="4 workers, `prefetch_factor` 2",
        links=[
            Link("trajectory dataset base class", "datasets.py", 22, 160,
                 "class BaseDataset(Dataset):"),
            Link("context + goal frame and action sampling", "datasets.py", 161, 210,
                 "class TrainingDataset(BaseDataset):"),
        ],
        differs=[
            "synthetic H.264 egocentric episodes with 4-DoF states and actions generated by `prepare.py`",
            "reads fixed frame offsets (`[-3, -2, -1, 0, +8]`) and 8-step action chunks clamped to episode boundaries",
        ]),
}
# fmt: on


def url(repo: str, sha: str, link: Link) -> str:
    lines = f"L{link.first}" if link.first == link.last else f"L{link.first}-L{link.last}"
    plain = "?plain=1" if link.path.endswith(".ipynb") else ""  # (a notebook's lines exist in its source view only)
    return f"https://github.com/{repo}/blob/{sha}/{link.path}{plain}#{lines}"


def section(name: str) -> str:
    """The entry's "Upstream" section, as markdown."""
    u = ENTRIES[name]
    out = ["## Upstream",
           f"[{u.repo}](https://github.com/{u.repo}/tree/{u.sha}) at commit `{u.sha}` ({u.release}).", "",
           f"- The \"upstream default\" row runs {u.runs}.",
           f"- Upstream's own machine settings: {u.defaults}. The bench tunes workers and prefetch for the machine it "
           "runs on and prints what it chose.", "", "| what | upstream code |", "|---|---|"]
    for repo, sha, links in [(u.repo, u.sha, u.links), *u.also]:
        out += [f"| {k.what} | [`{k.path}`, line {k.first}]({url(repo, sha, k)}) |" for k in links]
    out += ["", "Where our loader differs from upstream's:", "", *(f"- {d}" for d in u.differs)] if u.differs else \
        ["", "Our loader does not differ from upstream's in anything but the tuned settings."]
    return "\n".join(out) + "\n"


def pages(name: str) -> list[str]:
    return [os.path.join(HERE, name, "README.md"), os.path.join(DOCS, f"{name}.md")]


def with_section(text: str, new: str) -> str:
    """`text` with its "Upstream" section replaced, or added at the end."""
    m = re.search(r"^## Upstream\n.*?(?=^## |\Z)", text, re.S | re.M)
    if m:
        rest = text[m.end():]
        return text[:m.start()] + new + ("\n" + rest if rest else "")
    return text.rstrip("\n") + "\n\n" + new


def verify() -> int:
    """The links whose file at the commit does not hold the recorded text at the recorded line."""
    bad, files = 0, {}
    for name, u in ENTRIES.items():
        for repo, sha, links in [(u.repo, u.sha, u.links), *u.also]:
            for k in links:
                at = f"https://raw.githubusercontent.com/{repo}/{sha}/{k.path}"
                if at not in files:
                    files[at] = urllib.request.urlopen(at, timeout=30).read().decode().split("\n")
                ok = k.last <= len(files[at]) and files[at][k.first - 1].strip().startswith(k.text)
                bad += not ok
                print("ok  " if ok else "BAD ", name, k.what, url(repo, sha, k))
    return bad


if __name__ == "__main__":
    if "--write" in sys.argv:
        for entry in ENTRIES:
            for page in pages(entry):
                with open(page) as f:
                    old = f.read()
                with open(page, "w") as f:
                    f.write(with_section(old, section(entry)))
    if "--verify" in sys.argv:
        sys.exit(1 if verify() else 0)
