"""`forebay-manifest`: build a forebay manifest from a Lance dataset (the command-line form of `build_manifest`)."""
from __future__ import annotations

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command.

    Args:
        argv: Arguments; `None`: the process's."""
    from forebay.lance import build_manifest

    ap = argparse.ArgumentParser(prog="forebay-manifest", description=__doc__)
    ap.add_argument("uri", help="Lance dataset URI (a path or s3://...)")
    ap.add_argument("--out", default=None, help="output directory (default: <uri>/_forebay)")
    ap.add_argument("--blob", action="append", required=True, dest="blobs", help="a blob column to locate (repeat)")
    ap.add_argument("--column", action="append", default=[], dest="columns", help="a column to carry (repeat)")
    ap.add_argument("--version", type=int, default=None, help="dataset version to pin (default: latest)")
    ap.add_argument("--storage-option", action="append", default=[], metavar="K=V",
                    help="object-store option, e.g. aws_endpoint=http://localhost:9000")
    a = ap.parse_args(argv)
    so = dict(kv.split("=", 1) for kv in a.storage_option) or None
    s = build_manifest(a.uri, a.blobs, a.columns, a.out, a.version, so)
    print(f"manifest: {s['rows']} rows, {s['objects']} objects, {s['fragments']} fragments, v{s['dataset_version']}, "
          f"fallback rows {s['fallback_rows']}; {s['seconds']:.2f} s; {s['bytes'] / 1e6:.2f} MB on disk")


if __name__ == "__main__":
    main()
