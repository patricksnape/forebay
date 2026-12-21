"""Lightweight, immutable declarations of what a pipeline's columns are.

Each is an image, a follower of one, or a companion of a follower.

`forebay.Image(...)` and `forebay.Tensor(..., role=, belongs_to=)` carry them
(`forebay.sources.declared`). They need no pipeline: training reads them as its targets
([`targets`][forebay._declare.targets]) and priming takes the same ones
(`forebay.prime(..., sources=)`), so a resize at prime time reaches every follower of an image
exactly once, in its image's frame.

A companion (`Role.NONE` with `belongs_to=` a follower, such as the classes of the boxes) has one
element per element of its follower in every sample: when a stage drops or reorders the follower's
elements, its companions move with them ([`check_aligned`][forebay._declare.check_aligned] checks
the counts per row from the manifest). Stages find their columns by role:
[`mosaic`][forebay._declare.mosaic] moves the image's `BOXES` follower and its companions, and
[`heatmaps`][forebay._declare.heatmaps] draws the image's points with the coordinates their role
says, and [`follow_crops`][forebay._declare.follow_crops] moves an image's followers with the plan's
crop box and its jitter."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from forebay.keys import kept_of
from forebay.options import Coords, Role, check_option

if TYPE_CHECKING:
    from forebay import Dataset, Pack
    from forebay.heatmap import HeatmapStage, Heatmaps
    from forebay.geometric import FollowCrops
    from forebay.mosaic import Mosaic, MosaicStage

#: The roles that follow an image's geometry: each names the image it belongs to.
FOLLOWING = frozenset(
    {
        Role.MASK,
        Role.DEPTH,
        Role.VECTOR_FIELD,
        Role.POINTS,
        Role.POINTS_INDEX,
        Role.BOXES,
        Role.INTRINSICS,
    }
)


@dataclass(frozen=True)
class Source:
    """A column and what it is.

    Args:
        column: The dataset column.
        role: `Role.IMAGE` for an image, a following role for a column that follows one, `Role.NONE`
            otherwise.
        belongs_to: The image a following role belongs to (required for one); with `Role.NONE`, the
            follower this column is a companion of (one element per element of it); none for an
            image.

    Raises:
        TypeError: `role` is not a `forebay.Role`.
        ValueError: A following role names no image, an image names something, or a column names
            itself."""

    column: str
    role: Role = Role.NONE
    belongs_to: str | None = None

    def __post_init__(self) -> None:
        check_option(self.role, (Role,), "Source(role=)")
        if self.role in FOLLOWING and not self.belongs_to:
            raise ValueError(
                f"Source({self.column!r}, role={self.role}): a following role needs belongs_to= "
                "(the image it follows)"
            )
        if self.role is Role.IMAGE and self.belongs_to is not None:
            raise ValueError(
                f"Source({self.column!r}, role={self.role}): an image belongs to nothing"
            )
        if self.belongs_to == self.column:
            raise ValueError(f"Source({self.column!r}): a column cannot follow itself")


def image(column: str) -> Source:
    """An image column."""
    return Source(column, Role.IMAGE)


def follower(column: str, role: Role, belongs_to: str) -> Source:
    """A column that follows image `belongs_to`'s geometry with `role`."""
    return Source(column, role, belongs_to)


def companion(column: str, belongs_to: str) -> Source:
    """A column with one element per element of follower `belongs_to` (the classes of its boxes)."""
    return Source(column, Role.NONE, belongs_to)


def by_column(sources: Iterable[Source]) -> dict[str, Source]:
    """The declarations by column, checked together.

    Raises:
        ValueError: A column is declared twice, a follower belongs to a column not declared an
            image, or a companion to a column not declared a follower (a companion of a companion
            would make a chain, or a cycle)."""
    out: dict[str, Source] = {}
    for s in sources:
        if s.column in out:
            raise ValueError(f"sources: {s.column!r} is declared twice")
        out[s.column] = s
    for s in out.values():
        if s.belongs_to is None:
            continue
        to = out.get(s.belongs_to)
        if s.role in FOLLOWING and (to is None or to.role is not Role.IMAGE):
            raise ValueError(
                f"sources: {s.column!r} belongs to {s.belongs_to!r}, which is not declared an "
                f"image (images: {sorted(c for c, x in out.items() if x.role is Role.IMAGE)})"
            )
        if s.role not in FOLLOWING and (to is None or to.role not in FOLLOWING):
            raise ValueError(
                f"sources: companion {s.column!r} belongs to {s.belongs_to!r}, which is not "
                "declared a follower (followers: "
                f"{sorted(c for c, x in out.items() if x.role in FOLLOWING)}); a "
                "companion belongs to a follower, never to another companion"
            )
    return out


def companions(sources: Iterable[Source]) -> dict[str, tuple[str, ...]]:
    """Each follower's companions, in declaration order."""
    out: dict[str, tuple[str, ...]] = {}
    for c, s in by_column(sources).items():
        if s.role not in FOLLOWING and s.belongs_to is not None:
            out[s.belongs_to] = out.get(s.belongs_to, ()) + (c,)
    return out


def _row_lengths(ds: Dataset | Pack, column: str) -> np.ndarray:
    """Each row's element count of `column`.

    A list column's lengths, or a tensor column's rows (its bytes over the bytes of one row of its
    kind's shape).

    Raises:
        ValueError: The column is neither."""
    from forebay import _table
    from forebay.annotations import _manifest_scalars
    from forebay.kinds import _kinds_of
    from forebay.tools import _manifest as M

    table = _manifest_scalars(ds, text=False)
    if column in table:
        v = np.asarray(table[column])
        if v.dtype == object:
            return np.asarray([len(x) for x in v], np.int64)
        raise ValueError(f"companions: {column!r} holds one value per row, not one per element")
    k = _kinds_of(ds).get(column)
    if k is None or k.dtype is None or not k.shape:
        raise ValueError(
            f"companions: {column!r} is neither a list column nor a tensor column with a "
            "recorded kind"
        )
    endpoint = getattr(ds, "endpoint", None)
    version = M.manifest_path(ds._root.rstrip("/") + "/_forebay", endpoint)
    rows = M.grouped_locations(version, [column], endpoint) or _table.read(
        version + "/rows.arrow", endpoint
    )
    per = np.dtype(k.dtype.value).itemsize * int(
        np.prod([d for d in k.shape[1:] if d is not None], dtype=np.int64)
    )
    return np.asarray(rows[f"{column}_len"], np.int64) // max(per, 1)


def check_aligned(ds: Dataset | Pack, sources: Iterable[Source]) -> None:
    """Check row by row from the manifest that each companion has as many elements as its follower.

    Equal totals are not enough: boxes of counts (0, 2) and classes of counts (1, 1) are refused at
    row 0.

    Raises:
        ValueError: A row's counts differ (the message names the first such row and both counts)."""
    for follower, comps in companions(sources).items():
        n = _row_lengths(ds, follower)
        for c in comps:
            m = _row_lengths(ds, c)
            bad = np.flatnonzero(n != m)
            if len(bad):
                r = int(bad[0])
                raise ValueError(
                    f"companions: row {r} has {int(n[r])} elements of {follower!r} but "
                    f"{int(m[r])} of its companion {c!r} ({len(bad)} rows differ)"
                )


def _only(sources: Iterable[Source], image: str, roles: frozenset[Role], what: str) -> Source:
    """The one follower of `image` with one of `roles`.

    Raises:
        ValueError: There is none, or several."""
    found = [s for s in by_column(sources).values() if s.belongs_to == image and s.role in roles]
    if len(found) != 1:
        names = ", ".join(f"{s.column!r} ({s.role})" for s in found) or "none"
        raise ValueError(
            f"{what}: needs one follower of {image!r} with role "
            f"{' or '.join(sorted(str(r) for r in roles))}; found {names}"
        )
    return found[0]


#: The coordinates each point role says.
COORDS = {Role.POINTS: Coords.CONTINUOUS, Role.POINTS_INDEX: Coords.INDEX}


def heatmaps(hm: Heatmaps, sources: Iterable[Source]) -> HeatmapStage:
    """The heatmaps stage of `hm.image`'s points follower, in the coordinates its role says.

    Raises:
        ValueError: The image (`hm.image`) has no points follower, or several."""
    from forebay.heatmap import HeatmapStage

    s = _only(sources, hm.image, frozenset(COORDS), "Heatmaps")
    return HeatmapStage(hm, s.column, COORDS[s.role])


def follow_crops(
    sources: Iterable[Source], image: str = "image", crop_key: str = "crop"
) -> FollowCrops:
    """The stage that moves `image`'s followers with its engine's crops (`batch[crop_key]`).

    The crops are the plan's crop box with its jitter, then the decoder's resize; the followers move
    natively (the geometric executor), on the host or the device.

    Raises:
        ValueError: `image` has no followers."""
    from forebay.geometric import FollowCrops

    follow = {
        c: s.role
        for c, s in by_column(sources).items()
        if s.role in FOLLOWING and s.belongs_to == image
    }
    if not follow:
        raise ValueError(f"follow_crops: {image!r} has no followers")
    return FollowCrops(follow, image, crop_key)


def mosaic(m: Mosaic, sources: Iterable[Source], image: str = "image") -> MosaicStage:
    """The mosaic stage of `image`'s boxes follower.

    Its companions move with the boxes, and `kept_of(boxes)` gives each kept box's source slot and
    index there (for maps that carry more per box, such as polygons).

    Raises:
        ValueError: The image has no boxes follower, or several, or no companion to carry as the
            classes."""
    from forebay.mosaic import MosaicStage

    srcs = list(sources)
    boxes = _only(srcs, image, frozenset({Role.BOXES}), "Mosaic").column
    comps = companions(srcs).get(boxes, ())
    if not comps:
        raise ValueError(
            f"Mosaic: the boxes {boxes!r} have no companion (the classes): declare one with "
            f"companion('cls', belongs_to={boxes!r})"
        )
    return MosaicStage(m, boxes, comps[0], companions=comps[1:], kept=kept_of(boxes), image=image)


def targets(sources: Iterable[Source]) -> Mapping[str, Role]:
    """The targets a pipeline's transforms move: each follower's role by its batch key."""
    return {c: s.role for c, s in by_column(sources).items() if s.role in FOLLOWING}
