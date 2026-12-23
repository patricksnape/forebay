"""STAR face-alignment augmentation (ZhenglinZhou/STAR lib/dataset/augmentation.py, conf/alignment.py
300W; MIT), ported: Flip (p 0.5, 300W flip_mapping, x' = w - 1 - x), GetCropMatrix (face centre ->
output centre, align_corners), GetRandomGeometryMatrix (normal draws: shift N(0, 0.05) x (S - 1),
rotation N(0, 18 degrees), scale N(1, 0.1), about the output centre), one cv2 warp of image and
landmarks by geo @ crop. Applied per clip (one draw for all its frames) to 300VW face tracks.

Upstream (README.md links each line, and says where this differs):
https://github.com/ZhenglinZhou/STAR/tree/9b125749b0d35766ed83d047036d1aa5e384984c
"""
import math
import random

import numpy as np

FLIP_300W = ((0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9),
             (17, 26), (18, 25), (19, 24), (20, 23), (21, 22), (31, 35), (32, 34),
             (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
             (48, 54), (49, 53), (50, 52), (61, 63), (60, 64), (67, 65), (58, 56), (59, 55))


def _rot_scale(angle, scale, shift, fc, tc):
    c, s = math.cos(angle), math.sin(angle)
    a, b = scale * c, scale * s
    return np.array([[a, -b, tc[0] - a * fc[0] + b * fc[1] + shift[0]],
                     [b, a, tc[1] - b * fc[0] - a * fc[1] + shift[1]], [0, 0, 1.0]])


def draws(n, size=256, seed=0):
    """STAR's random decisions for n samples: flip, rotation (rad), scale, shift (px)."""
    random.seed(seed)
    np.random.seed(seed)
    out = []
    for _ in range(n):
        flip = random.random() < 0.5  # Flip.process: flipped unless random() >= 0.5
        shift = np.random.normal(0.0, 0.05, size=[2]) * (size - 1)
        rot = np.random.normal(0.0, math.pi / 180 * 18)
        scale = np.random.normal(1.0, 0.1)
        out.append((flip, rot, scale, shift))
    return out
