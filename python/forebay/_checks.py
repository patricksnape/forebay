"""Checks of the numbers a caller passes: each names the argument and what it takes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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


def positive(v: float, where: str) -> None:
    """Check a size or a time that has to be more than nothing.

    Raises:
        TypeError: `v` is not a number.
        ValueError: `v` is 0, negative or not finite."""
    number(v, where)
    if not 0 < v < float("inf"):
        raise ValueError(f"{where}: more than 0, not {v}")


def not_negative(v: float, where: str) -> None:
    """Check a size where 0 means none.

    Raises:
        TypeError: `v` is not a number.
        ValueError: `v` is negative or not finite."""
    number(v, where)
    if not 0 <= v < float("inf"):
        raise ValueError(f"{where}: 0 or more, not {v}")


def _span(v: object, where: str) -> tuple[float, float]:
    """`v` as `(lo, hi)`: two finite numbers in order.

    Raises:
        TypeError: `v` is not a pair, or holds something other than numbers.
        ValueError: A number is not finite, or `lo` is above `hi`."""
    if not isinstance(v, (tuple, list, np.ndarray)) or len(v) != 2:
        raise TypeError(f"{where}: a pair (lo, hi), not {v!r}")
    for x in v:
        number(x, where)
    lo, hi = float(v[0]), float(v[1])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError(f"{where}: finite numbers, not {tuple(v)}")
    if lo > hi:
        raise ValueError(f"{where}: (lo, hi) with lo <= hi, not {tuple(v)}")
    return lo, hi


def span(v: object, where: str) -> None:
    """Check a range of any numbers: `(lo, hi)`, finite and in order."""
    _span(v, where)


def span_from_zero(v: object, where: str) -> None:
    """Check a range whose numbers cannot be negative."""
    if _span(v, where)[0] < 0:
        raise ValueError(f"{where}: 0 or more, not {v}")


def positive_span(v: object, where: str) -> None:
    """Check a range whose numbers have to be more than 0."""
    if _span(v, where)[0] <= 0:
        raise ValueError(f"{where}: more than 0, not {v}")


def fields(check: Callable[[Any, str], None], spec: object, names: str, where: str = "") -> None:
    """Check fields of a declaration, in its `__post_init__`. A field left at `None` is skipped.

    Args:
        check: One of the checks above.
        spec: The declaration.
        names: The names of the fields, separated by spaces.
        where: The module path a message puts before the class name, such as `"forebay.tuning."`."""
    for name in names.split():
        v = getattr(spec, name)
        if v is not None:
            check(v, f"{where}{type(spec).__name__}({name}=)")


def one_or_more(v: int, where: str) -> None:
    """Check a count of things there has to be at least one of."""
    at_least(v, 1, where)


def zero_or_more(v: int, where: str) -> None:
    """Check a count where 0 means none."""
    at_least(v, 0, where)
