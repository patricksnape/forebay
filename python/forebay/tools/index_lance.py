"""Index a Lance dataset in place: write its forebay manifest (the command-line form of `forebay.lance.index`).

    python -m forebay.tools.index_lance URI [--blob image ...] [--column label ...] [--out DIR] [--version N]
        [--endpoint URL]

Without `--blob`, every blob and binary column is indexed; without `--column`, every column of numbers, booleans
or strings is carried. Needs pylance (`pip install 'forebay[lance]'`).
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command.

    Args:
        argv: Arguments; `None`: the process's."""
    from forebay import lance

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("uri", help="the Lance dataset (a path or s3://...)")
    ap.add_argument("--out", default=None, help="where to write the manifest (default: <uri>/_forebay)")
    ap.add_argument("--blob", action="append", default=None, dest="blobs", help="a media column (repeat)")
    ap.add_argument("--column", action="append", default=None, dest="columns", help="a column to carry (repeat)")
    ap.add_argument("--version", type=int, default=None, help="the dataset version to index (default: latest)")
    ap.add_argument("--endpoint", default=None, help="S3 endpoint of an S3-compatible store")
    a = ap.parse_args(argv)
    r = lance.index(a.uri, a.blobs, a.columns, a.out, a.version, a.endpoint)
    print(f"manifest: {r.rows} rows, media {r.blobs} in {r.objects} files, columns {r.columns}, v{r.version} "
          f"-> {r.manifest}")


if __name__ == "__main__":
    main()
