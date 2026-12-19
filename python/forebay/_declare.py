"""Lightweight, immutable declarations of what a pipeline's columns are: an image, or a follower of one.

Private until the API switch, where `forebay.Image(...)` and `forebay.Tensor(..., role=, belongs_to=)` carry them.
They need no pipeline: training reads them as its targets ([`targets`][forebay._declare.targets]) and priming takes
the same ones (`forebay.prime(..., _sources=)`), so a resize at prime time reaches every follower of an image exactly
once, in its image's frame."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from forebay.options import Role, check_option

#: The roles that follow an image's geometry: each names the image it belongs to.
FOLLOWING = frozenset({Role.MASK, Role.DEPTH, Role.VECTOR_FIELD, Role.POINTS, Role.POINTS_INDEX, Role.BOXES,
                       Role.INTRINSICS})


@dataclass(frozen=True)
class Source:
    """A column and what it is.

    Args:
        column: The dataset column.
        role: `Role.IMAGE` for an image, a following role for a column that follows one, `Role.NONE` otherwise.
        belongs_to: The image a following role belongs to (required for one; none for an image or `Role.NONE`).

    Raises:
        TypeError: `role` is not a `forebay.Role`.
        ValueError: A following role names no image, or another role names one."""

    column: str
    role: Role = Role.NONE
    belongs_to: str | None = None

    def __post_init__(self) -> None:
        check_option(self.role, (Role,), "Source(role=)")
        if self.role in FOLLOWING and not self.belongs_to:
            raise ValueError(f"Source({self.column!r}, role={self.role}): a following role needs belongs_to= (the "
                             "image it follows)")
        if self.role not in FOLLOWING and self.belongs_to is not None:
            raise ValueError(f"Source({self.column!r}, role={self.role}): only a following role belongs to an image")
        if self.belongs_to == self.column:
            raise ValueError(f"Source({self.column!r}): a column cannot follow itself")


def image(column: str) -> Source:
    """An image column."""
    return Source(column, Role.IMAGE)


def follower(column: str, role: Role, belongs_to: str) -> Source:
    """A column that follows image `belongs_to`'s geometry with `role`."""
    return Source(column, role, belongs_to)


def by_column(sources: Iterable[Source]) -> dict[str, Source]:
    """The declarations by column, checked together.

    Raises:
        ValueError: A column is declared twice, or a follower belongs to a column not declared an image."""
    out: dict[str, Source] = {}
    for s in sources:
        if s.column in out:
            raise ValueError(f"sources: {s.column!r} is declared twice")
        out[s.column] = s
    for s in out.values():
        if s.belongs_to is not None and (s.belongs_to not in out or out[s.belongs_to].role is not Role.IMAGE):
            raise ValueError(f"sources: {s.column!r} belongs to {s.belongs_to!r}, which is not declared an image "
                             f"(images: {sorted(c for c, x in out.items() if x.role is Role.IMAGE)})")
    return out


def targets(sources: Iterable[Source]) -> Mapping[str, Role]:
    """The followers as a training pipeline's `transform(targets=)`."""
    return {c: s.role for c, s in by_column(sources).items() if s.role in FOLLOWING}
