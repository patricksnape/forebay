"""Checks of the numbers a caller passes: each names the argument and what it takes."""

from __future__ import annotations

import numpy as np


def whole(v: object, where: str) -> None:
    """Raise TypeError unless `v` is a whole number (a Python or NumPy integer)."""
    if not isinstance(v, (int, np.integer)):
        raise TypeError(f"{where}: a whole number, not {type(v).__name__} ({v!r})")


def at_least(v: int, low: int, where: str) -> None:
    """Check a count.

    Raises:
        TypeError: `v` is not a whole number.
        ValueError: `v` is below `low`."""
    whole(v, where)
    if v < low:
        raise ValueError(f"{where}: {low} or more, not {v}")


def from_zero(v: int, where: str) -> None:
    """Check an epoch, step or position, which count from 0.

    Raises:
        TypeError: `v` is not a whole number.
        ValueError: `v` is negative."""
    whole(v, where)
    if v < 0:
        raise ValueError(f"{where}: counted from 0, so not {v}")


def number(v: object, where: str) -> None:
    """Raise TypeError unless `v` is a real number (a Python or NumPy one)."""
    if not isinstance(v, (int, float, np.integer, np.floating)):
        raise TypeError(f"{where}: a number, not {type(v).__name__} ({v!r})")


def fraction(v: float, where: str) -> None:
    """Check a probability or a share.

    Raises:
        TypeError: `v` is not a number.
        ValueError: `v` is not from 0 to 1."""
    number(v, where)
    if not 0 <= v <= 1:
        raise ValueError(f"{where}: from 0 to 1, not {v}")
