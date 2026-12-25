"""RAFT's FlowAugmentor photometric parts, ported (princeton-vl/RAFT core/utils/augmentor.py, BSD):
- color_transform: with probability 0.2 (asymmetric_color_aug_prob) each frame gets its own
  ColorJitter(0.4, 0.4, 0.4, 0.5 / 3.14) draw; otherwise one draw on the stacked pair;
- eraser_transform: with probability 0.5, randint(1, 3) boxes on img2, corners uniform in the
  image, sides randint(50, 100), filled with img2's mean colour.
(The spatial part is forebay.geometric's RandomScale / HFlip / VFlip / RandomCrop, checked in
bench/spec/check_sintel.py.) `draws` records the random decisions of n samples.

Upstream (README.md links each line, and says where this differs):
https://github.com/princeton-vl/RAFT/tree/2888e15a51fa41140771d3f498ed8023cff098d1
"""
import numpy as np


def draws(n: int, ht: int, wd: int, seed: int = 0):
    rs = np.random.RandomState(seed)
    asym, erase, count, sizes = [], [], [], []
    for _ in range(n):
        asym.append(rs.rand() < 0.2)  # color_transform
        if rs.rand() < 0.5:  # eraser_transform
            erase.append(True)
            k = rs.randint(1, 3)
            count.append(k)
            for _ in range(k):
                rs.randint(0, wd), rs.randint(0, ht)
                sizes += [rs.randint(50, 100), rs.randint(50, 100)]
        else:
            erase.append(False)
    return np.array(asym), np.array(erase), np.array(count), np.array(sizes)
