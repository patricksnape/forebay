"""Block masks of an image's patches ([`Pipeline.block_masks`][forebay.Pipeline.block_masks]).

They are the masks of masked image modelling, drawn as BEiT, iBOT and DINOv2 draw them: rectangles
are added at random until they cover the wanted share of the patches. The masks are made in Rust
from each sample's draw key.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING

import numpy as np

from forebay._checks import at_least, fields, fraction, one_or_more, positive, span_from_zero
from forebay._typing import Batch
from forebay.keys import count_of, mask_of
from forebay.random import batch_draws, salted

if TYPE_CHECKING:
    from forebay import _forebay


@dataclass(frozen=True)
class BlockMasks:
    """Mask blocks of each image's patches, as BEiT, iBOT and DINOv2 do.

    Each image is masked with probability `p`. A masked image draws the share of its patches to hide
    from `ratio`, then adds rectangles of random area, shape and place until they cover that share.
    It stops early when ten rectangles in a row do not fit, so a mask can cover a little less.

    Args:
        grid: The number of patches, `(rows, columns)`: the image's size over the model's
            patch size.
        ratio: The least and the greatest share of the patches to mask.
        p: The probability that an image is masked.
        min_patches: The least area a rectangle is drawn with, in patches. The last rectangles are
            smaller when less than this is left to cover.
        aspect: The least ratio of a rectangle's height to its width; the greatest is its inverse.
        columns: The images to mask, by batch key. `None`: the pipeline's only image.

    Raises:
        TypeError: A value has the wrong type.
        ValueError: `grid` or `min_patches` is below 1, `ratio` is not two shares in order, `p` is
            not from 0 to 1, or `aspect` is not above 0 and at most 1.
    """

    grid: tuple[int, int]
    _: KW_ONLY
    ratio: tuple[float, float] = (0.1, 0.5)
    p: float = 0.5
    min_patches: int = 4
    aspect: float = 0.3
    columns: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        rows, cols = self.grid
        for n in (rows, cols):
            at_least(n, 1, "BlockMasks(grid=)")
        fields(span_from_zero, self, "ratio")
        fields(fraction, self, "p aspect")
        fields(positive, self, "aspect")
        fields(one_or_more, self, "min_patches")
        fraction(self.ratio[1], "BlockMasks(ratio=)")
        if isinstance(self.columns, str):
            raise TypeError(f"BlockMasks(columns={self.columns!r}): a sequence of batch keys")
        object.__setattr__(self, "grid", (int(rows), int(cols)))
        object.__setattr__(self, "columns", None if self.columns is None else tuple(self.columns))


class BlockMaskStage:
    """The map stage that adds the masks of the image columns `columns`.

    Args:
        masks: The settings.
        columns: Each image's batch key, and the salt of its random group."""

    def __init__(self, masks: BlockMasks, columns: Sequence[tuple[str, int]]) -> None:
        self.masks, self.columns = masks, tuple(columns)

    def writes(self) -> tuple[str, ...]:
        """The keys the stage adds to the batch: each image's masks and their counts."""
        masks = [mask_of(c) for c, _ in self.columns]
        return (*masks, *map(count_of, masks))

    def _spec(self) -> _forebay.BlockMaskSpec:
        from forebay import _forebay

        m = self.masks
        lo, hi = m.ratio
        return _forebay.BlockMaskSpec(
            grid=m.grid,
            ratio=(float(lo), float(hi)),
            p=float(m.p),
            min_patches=int(m.min_patches),
            aspect=float(m.aspect),
        )

    def _native(
        self, columns: Mapping[str, tuple[int | None, str | None]]
    ) -> _forebay.DeliveryStage:
        """The stage for a delivery thread; `columns` says where each batch column is."""
        from forebay import _forebay

        images = [(columns[c], salt, mask_of(c), count_of(mask_of(c))) for c, salt in self.columns]
        return _forebay.DeliveryStage.block_masks(self._spec(), images)

    def __call__(self, batch: Batch) -> Batch:
        """Add the masks to the batch.

        Args:
            batch: The batch; it needs its draw keys and the image columns.

        Returns:
            A new batch with the masks, beside the images, and their counts, in host memory."""
        from forebay import _forebay
        from forebay._arrays import adapter, cuda_device, library

        out = dict(batch)
        for c, salt in self.columns:
            draws = salted(batch_draws(batch), salt)
            masks, counts = _forebay.block_masks(self._spec(), draws)
            kind = library(batch[c])
            lib = adapter("dlpack" if kind == "forebay" else kind, cuda_device(batch[c]))
            made = np.frombuffer(masks, np.bool_).reshape(len(draws), -1)
            out[mask_of(c)] = lib.device(made)
            out[count_of(mask_of(c))] = lib.host(np.frombuffer(counts, np.int64))
        return out
