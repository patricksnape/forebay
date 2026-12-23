"""mmaction2 test-time multi-view sampling, ported (open-mmlab/mmaction2
mmaction/datasets/transforms/loading.py SampleFrames._get_test_clips, processing.py ThreeCrop;
Apache-2.0). VideoMAE / mmaction K400 test: SampleFrames(clip_len 16, frame_interval 4,
num_clips 5, test_mode), Resize(-1, 224), ThreeCrop(224): 5 x 3 = 15 views per video, scores
averaged.

Upstream (README.md links each line, and says where this differs):
https://github.com/open-mmlab/mmaction2/tree/a5a167dff2399e2d182a60332325f9c0d4663517
"""
import numpy as np


def test_clips(total_frames: int, clip_len: int = 16, frame_interval: int = 4, num_clips: int = 5):
    """Frame indices [num_clips, clip_len] (out_of_bound_opt 'loop')."""
    ori = clip_len * frame_interval
    avg = (total_frames - ori + 1) / float(num_clips)
    if total_frames > ori - 1:
        offs = (np.arange(num_clips) * avg + avg / 2.0).astype(np.int32)
    else:
        offs = np.zeros((num_clips,), np.int32)
    inds = offs[:, None] + np.arange(clip_len)[None] * frame_interval
    return np.mod(inds, total_frames)


def three_crops(w: int, h: int, short: int = 224):
    """ThreeCrop boxes after Resize(-1, short), mapped back to source pixels: (x0, y0, x1, y1) for
    mmaction's order (first, last, centre along the long side)."""
    s = short / min(w, h)
    rw, rh = int(w * s + 0.5), int(h * s + 0.5)  # mmcv rescale_size rounds
    if rh == short:
        step = (rw - short) // 2
        offs = [(0, 0), (2 * step, 0), (step, 0)]
    else:
        step = (rh - short) // 2
        offs = [(0, 0), (0, 2 * step), (0, step)]
    return [((x / s), (y / s), (x + short) / s, (y + short) / s) for x, y in offs]
