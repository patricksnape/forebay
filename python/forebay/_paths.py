"""Location handling shared by the datasets, the indexing tools and prime."""
from __future__ import annotations

import os


def location(uri: str) -> str:
    """Return `uri` with a local path made absolute (`~` expanded); URLs (`s3://`, `http://`, ...) unchanged.

    Manifests record their objects relative to the store root, so a dataset written or opened through a
    path relative to the current directory must be resolved once, where it enters the API.

    Args:
        uri: A local path or a URL.

    Returns:
        The absolute local path, or `uri` itself for a URL."""
    if "://" in uri:
        return uri
    return os.path.abspath(os.path.expanduser(uri))
