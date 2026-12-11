"""Get-or-create for forebay's process-wide caches, safe when threads race (free-threaded Python included).

Each cache (native executors, kernel stages, compiled kernels, worker pools) holds objects that are costly or must
exist once: two threads that miss the same key at once would otherwise both build it, which compiles kernels twice
or starts two worker pools.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, MutableMapping
from typing import TypeVar

K = TypeVar("K")
V = TypeVar("V")

# (re-entrant: making one cached object may make another, as an executor compiles its kernels first)
_LOCK = threading.RLock()


def once(cache: MutableMapping[K, V], key: K, make: Callable[[], V]) -> V:
    """Return `cache[key]`, made by `make()` and stored the first time any thread asks for it.

    A hit takes no lock. A miss takes a process-wide lock and checks again, so `make` runs once per key.

    Args:
        cache: The cache.
        key: The key.
        make: Makes the value. It may itself call `once`.

    Returns:
        The cached value."""
    v = cache.get(key)
    if v is not None:
        return v
    with _LOCK:
        v = cache.get(key)
        if v is None:
            v = cache[key] = make()
        return v


def locked() -> threading.RLock:
    """Return the lock `once` takes, for a cache that is filled some other way."""
    return _LOCK
