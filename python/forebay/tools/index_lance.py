r"""Index a Lance dataset in place: write its forebay manifest (CLI form of `forebay.lance.index`).

    python -m forebay.tools.index_lance LANCE_DIR [--blob image ...] [--column label ...] \
        [--manifest-dir DIR] [--version N] [--endpoint URL]

Without `--blob`, every blob and binary column is indexed; without `--column`, every column of
numbers, booleans or strings is carried. Needs pylance (`pip install 'forebay[lance]'`).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command.

    Args:
        argv: Arguments; `None`: the process's."""
    from forebay import lance

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("lance_dir", help="the Lance dataset (a path or s3://...)")
    ap.add_argument(
        "--manifest-dir", default=None, help="where to write the manifest (default: LANCE_DIR)"
    )
    ap.add_argument(
        "--blob", action="append", default=None, dest="blobs", help="a media column (repeat)"
    )
    ap.add_argument(
        "--column", action="append", default=None, dest="columns", help="a column to carry (repeat)"
    )
    ap.add_argument(
        "--version", type=int, default=None, help="the dataset version to index (default: latest)"
    )
    ap.add_argument("--endpoint", default=None, help="S3 endpoint of an S3-compatible store")
    a = ap.parse_args(argv)
    r = lance.index(
        a.lance_dir,
        blobs=a.blobs,
        columns=a.columns,
        manifest_dir=a.manifest_dir,
        version=a.version,
        endpoint=a.endpoint,
    )
    print(f"manifest: {r.rows} rows, columns {list(r.columns)} -> {r.manifest_path}")


if __name__ == "__main__":
    main()
