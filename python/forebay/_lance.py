"""Lance storage options and dataset detection (the datasets themselves: `forebay.lance`)."""
from __future__ import annotations

import os


def storage_options(uri: str, endpoint: str | None = None) -> dict[str, str] | None:
    """Lance storage options for `uri`.

    An S3 `endpoint` (S3-compatible stores) and the AWS credentials of the process's environment, as the S3
    reads elsewhere in forebay use them."""
    if not uri.startswith("s3://"):
        return None
    opts: dict[str, str] = {}
    if endpoint:
        opts["aws_endpoint"] = endpoint
        opts["allow_http"] = "true" if endpoint.startswith("http://") else "false"
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_REGION", "AWS_DEFAULT_REGION"):
        if os.environ.get(k):
            opts[k.lower()] = os.environ[k]
    return opts or None


def is_lance(uri: str, endpoint: str | None = None) -> bool:
    """Whether `uri` is a Lance dataset (not a manifest-only dataset of files, shards or records).

    A local one has `_versions/`; a remote one is opened."""
    if uri.startswith(("http://", "https://")):
        return False
    if "://" not in uri or uri.startswith("file://"):
        return os.path.isdir(os.path.join(uri.removeprefix("file://"), "_versions"))
    from forebay import lance

    try:
        lance.info(uri, storage_options(uri, endpoint))
        return True
    except Exception:  # noqa: BLE001 (not a Lance dataset)
        return False
