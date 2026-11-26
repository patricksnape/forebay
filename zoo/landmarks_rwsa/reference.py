"""STAR / RwSa face alignment on WFLW (98 landmarks): the constants of its WFLW data module
(data/data_WFLW/datamodule.py: the flip mapping and the face-part contours its edge maps trace),
and its training dataset (data/dataset.AlignmentDataset, from a checkout of the repo) for the
canonical rows."""
import os
import sys

FLIP_WFLW = ((0, 32), (1, 31), (2, 30), (3, 29), (4, 28), (5, 27), (6, 26), (7, 25), (8, 24), (9, 23), (10, 22),
             (11, 21), (12, 20), (13, 19), (14, 18), (15, 17),
             (33, 46), (34, 45), (35, 44), (36, 43), (37, 42), (38, 50), (39, 49), (40, 48), (41, 47),
             (60, 72), (61, 71), (62, 70), (63, 69), (64, 68), (65, 75), (66, 74), (67, 73),
             (55, 59), (56, 58),
             (76, 82), (77, 81), (78, 80), (87, 83), (86, 84),
             (88, 92), (89, 91), (95, 93), (96, 97))

#: (closed, point indices) per face part: contour, brows, nose line, nose, eyes, outer / inner lip.
CONTOURS = ((False, tuple(range(0, 33))), (True, tuple(range(33, 42))), (True, tuple(range(42, 51))),
            (False, tuple(range(51, 55))), (False, tuple(range(55, 60))), (True, tuple(range(60, 68))),
            (True, tuple(range(68, 76))), (True, tuple(range(76, 88))), (True, tuple(range(88, 96))))

SIZE = 256


def dataset(repo, tsv, image_dir, train=True, edge_maps=True):
    """RwSa's AlignmentDataset as its WFLW config builds it (256^2, mean 127.5, scale 1 / 127.5, crop
    from the tsv box, augmentation probability 1). edge_maps=False skips the edge-map labels (the
    same sample otherwise)."""
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from data.data_WFLW.datamodule import DataModuleWFLW
    from data.dataset import AlignmentDataset

    dm = DataModuleWFLW
    ds = AlignmentDataset(tsv, image_dir, image_size=(SIZE, SIZE), mean=(127.5, 127.5, 127.5), scale=1 / 127.5,
                          num_landmarks=dm.num_landmarks, crop_op=dm.crop_op, aug_prob=1.0 if train else 0.0,
                          edge_info=dm.edge_info, flip_mapping=dm.flip_mapping, is_training=train)
    if not edge_maps:
        import data.fast_labels as fl
        import torch

        n = len(dm.edge_info)
        fl.fast_edgemap = lambda ds, points, **_: torch.zeros(n, SIZE // 4, SIZE // 4)
        ds._generate_edgemap = lambda points: torch.zeros(n, SIZE // 4, SIZE // 4)
    return ds


def env():
    """The environment RwSa's training scripts set before workers fork: bit-exact fast labels
    (data/fast_labels.py) and one OpenCV thread per worker."""
    os.environ.setdefault("OLPCR_FAST_LABELS", "1")
    os.environ.setdefault("OLPCR_CV2_THREADS", "1")
