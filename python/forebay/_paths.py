"""Location handling shared by the datasets, the indexing tools and prime."""

from __future__ import annotations

import os
import re

_SCHEMES = ("file", "s3", "http", "https")
_SCHEME_HINTS = {
    "gs": "Google Cloud Storage serves the S3 API: use s3://bucket/prefix with "
    'endpoint="https://storage.googleapis.com" and HMAC keys in '
    "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY.",
    "gcs": "Google Cloud Storage serves the S3 API: use s3://bucket/prefix with "
    'endpoint="https://storage.googleapis.com" and HMAC keys in '
    "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY.",
    "hf": "Download the Hugging Face dataset (huggingface_hub.snapshot_download) and index the "
    "local copy with forebay.index, or read its files over "
    "https://huggingface.co/datasets/<repo>/resolve/<revision>/.",
}


def path_str(path: str | os.PathLike[str]) -> str:
    """Return a path argument as a string: a string unchanged, a `pathlib.Path` as its text.

    Args:
        path: A local path or a URL, as a string, or a local path as an `os.PathLike`.

    Returns:
        The string.

    Raises:
        TypeError: `path` is neither.
        ValueError: `path` is a `pathlib.Path` made from a URL, which drops one of its slashes."""
    if isinstance(path, str):
        return path
    text = os.fspath(path)
    if re.match(r"[a-z][a-z0-9+.-]+:[/\\](?![/\\])", text):
        raise ValueError(f"{text!r}: a pathlib.Path cannot hold a URL; pass the URL as a string")
    return text


def location(uri: str | os.PathLike[str]) -> str:
    """Return `uri` with a local path made absolute (`~` expanded).

    URLs (`s3://`, `http://`, ...) are unchanged. Manifests record their objects relative to the
    store root, so a dataset written or opened through a path relative to the current directory must
    be resolved once, where it enters the API.

    Args:
        uri: A local path or a URL.

    Returns:
        The absolute local path (a `file://` URL included), or the URL with its scheme in lower
        case.

    Raises:
        ValueError: `uri` is a URL whose scheme forebay does not read (forebay reads local paths, `file://`,
            `s3://` and `http(s)://`)."""
    uri = path_str(uri)
    if "://" in uri:
        scheme, rest = uri.split("://", 1)
        scheme = scheme.lower()
        if scheme not in _SCHEMES:
            raise ValueError(
                f"{uri!r}: forebay reads local paths, s3:// and http(s):// URLs, not {scheme}://. "
                + _SCHEME_HINTS.get(scheme, "")
            )
        # A local path: file:///C:/data on Windows is C:\data.
        if scheme == "file":
            from urllib.parse import urlparse
            from urllib.request import url2pathname

            return os.path.abspath(url2pathname(urlparse(uri).path))
        return f"{scheme}://{rest}"
    return os.path.abspath(os.path.expanduser(uri))
