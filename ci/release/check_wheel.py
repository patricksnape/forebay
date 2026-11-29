"""Check a release wheel before it is published.

    python ci/release/check_wheel.py WHEEL [WHEEL ...] [--version X.Y.Z]   (a WHEEL may be a glob: Windows' cmd
                                                                            does not expand them)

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

#: Bundled-library name stems allowed (the name up to its first '-' or '.': auditwheel's
#: libavcodec-1a2b3c4d.so.62, delvewheel's avcodec-63.dll, delocate's libavcodec.63.dylib).
ALLOWED = {"libavcodec", "libavutil", "libavformat", "libswscale", "libdav1d", "libturbojpeg", "libjpeg", "libgomp",
           "libstdc++", "libgcc_s", "avcodec", "avutil", "avformat", "swscale", "dav1d", "turbojpeg", "msvcp140"}
#: GPL-only libraries that must never be bundled.
GPL = ("libx264", "libx265", "libxvidcore", "libpostproc", "libfdk-aac", "librubberband", "libvidstab",
       "x264", "x265", "xvidcore", "postproc")
#: PyPI's default per-file limit (a project can ask for more).
MAX_BYTES = 100 * 1024 * 1024


def check(path: str, version: str | None) -> list[str]:
    errors = []
    with zipfile.ZipFile(path) as z:
        # (auditwheel / delvewheel: forebay.libs/; delocate: forebay/.dylibs/)
        libs = sorted(n for n in z.namelist() if n.startswith(("forebay.libs/", "forebay/.dylibs/")) and not n.endswith("/"))
        sizes = {i.filename: i.file_size for i in z.infolist()}
    if libs and "forebay/_bundled_licenses/README.txt" not in sizes:
        errors.append("bundles libraries but not their licences (forebay/_bundled_licenses: ci/release/before-all-*)")
    for lib in libs:
        stem = re.split(r"[-.]", lib.rsplit("/", 1)[1], maxsplit=1)[0]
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
        print(f"  {lib:56} {sizes[lib] / 2**20:7.1f} MiB")
    return errors


def main(argv: list[str]) -> int:
    version = None
    if "--version" in argv:
        i = argv.index("--version")
        version = argv[i + 1].removeprefix("v")
        argv = argv[:i] + argv[i + 2:]
    import glob

    wheels = [w for a in argv for w in (sorted(glob.glob(a)) if glob.has_magic(a) else [a])]
    if not wheels:
        print("ERROR no wheel", argv, file=sys.stderr)
        return 1
    errors = [f"{w}: {e}" for w in wheels for e in check(w, version)]
    for e in errors:
        print("ERROR", e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
