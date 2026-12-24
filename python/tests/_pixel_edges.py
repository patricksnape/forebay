"""Which output pixels of a geometric transform sample the source on the edge between two pixels."""

from collections.abc import Sequence

import numpy as np
import torch

from forebay import geometric


def on_pixel_edge(
    ops: Sequence[geometric.GeometricOp], draws: np.ndarray, height: int, width: int
) -> torch.Tensor:
    """[B, H, W] bool: the source point is within float32 rounding of a pixel's edge."""
    pr = geometric.params(ops, draws, height, width)
    x, y = geometric._source(pr, torch.device("cpu"))
    edge = max(height, width) * 2.0**-22
    return ((x - x.round()).abs() < edge) | ((y - y.round()).abs() < edge)
