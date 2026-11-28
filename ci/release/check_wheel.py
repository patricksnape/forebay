"""Check a release wheel before it is published.

    python ci/release/check_wheel.py WHEEL [WHEEL ...] [--version X.Y.Z]

- no GPL-only library is bundled (forebay is Apache-2.0; the wheel may carry LGPL / permissive libraries only:
  FFmpeg must be the LGPL build of ci/release/build-deps.sh, never a distribution's GPL one);
- only the expected native libraries are bundled (a new one means a new dependency: review its licence);
- the wheel is under PyPI's default file size limit;
- the wheel's version is the release's (the tag), when given.
Prints the bundled libraries and sizes; exits non-zero on any failure."""
from __future__ import annotations

import re
import sys
import zipfile

#: Bundled-library name stems allowed in forebay.libs (auditwheel's hashed copies: libavcodec-1a2b3c4d.so.62).
ALLOWED = {"libavcodec", "libavutil", "libdav1d", "libturbojpeg", "libjpeg", "libgomp", "libstdc++", "libgcc_s"}
#: GPL-only libraries that must never be bundled.
GPL = ("libx264", "libx265", "libxvidcore", "libpostproc", "libfdk-aac", "librubberband", "libvidstab")
#: PyPI's default per-file limit (a project can ask for more).
MAX_BYTES = 100 * 1024 * 1024


def check(path: str, version: str | None) -> list[str]:
    errors = []
    with zipfile.ZipFile(path) as z:
        libs = sorted(n.split("/", 1)[1] for n in z.namelist() if n.startswith("forebay.libs/") and not n.endswith("/"))
        sizes = {i.filename: i.file_size for i in z.infolist()}
    if libs and "forebay/_bundled_licenses/README.txt" not in sizes:
        errors.append("bundles libraries but not their licences (forebay/_bundled_licenses: ci/release/before-all-linux.sh)")
    for lib in libs:
        stem = re.sub(r"-[0-9a-f]{8}(?=\.so)", "", lib).split(".so")[0]
        if stem.startswith(GPL):
            errors.append(f"{lib}: GPL library bundled")
        elif stem not in ALLOWED:
            errors.append(f"{lib}: unexpected bundled library (add it to ALLOWED after a licence review)")
    import os

    size = os.path.getsize(path)
    if size > MAX_BYTES:
        errors.append(f"{size / 2**20:.0f} MiB: over PyPI's {MAX_BYTES / 2**20:.0f} MiB default limit")
    m = re.match(r"forebay-([^-]+)-", os.path.basename(path))
    if version is not None and (m is None or m.group(1) != version):
        errors.append(f"version {m.group(1) if m else '?'} != release {version}")
    print(f"{os.path.basename(path)}: {size / 2**20:.1f} MiB, {len(libs)} bundled libraries")
    for lib in libs:
        print(f"  {lib:48} {sizes['forebay.libs/' + lib] / 2**20:7.1f} MiB")
    return errors


def main(argv: list[str]) -> int:
    version = None
    if "--version" in argv:
        i = argv.index("--version")
        version = argv[i + 1].removeprefix("v")
        argv = argv[:i] + argv[i + 2:]
    errors = [f"{w}: {e}" for w in argv for e in check(w, version)]
    for e in errors:
        print("ERROR", e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
