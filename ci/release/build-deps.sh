#!/bin/bash
# Native dependencies of a release wheel, built from source into $PREFIX (Linux: inside the manylinux container,
# AlmaLinux 8, manylinux_2_28; Windows: an MSYS2 bash with the MSVC environment, MSYS2_PATH_TYPE=inherit, see
# ci/release/build-deps-windows.ps1), so the wheel bundles only what forebay uses, under permissive / LGPL licences:
#   - dav1d (BSD-2): the AV1 decoder libavcodec wraps;
#   - FFmpeg (LGPL-2.1, --disable-gpl --disable-nonfree): libavcodec + libavutil with only the decoders forebay
#     calls (h264, hevc, libdav1d) and their parsers; no programs, formats, filters, encoders or devices;
#   - libjpeg-turbo 3 (IJG / BSD-3 / zlib): the CPU JPEG path (turbojpeg-sys needs >= 3.0).
# Usage: ci/release/build-deps.sh [PREFIX]   (default /opt/forebay-deps); then
#   export PKG_CONFIG_PATH=$PREFIX/lib/pkgconfig:$PREFIX/lib64/pkgconfig LD_LIBRARY_PATH=$PREFIX/lib:$PREFIX/lib64
set -euo pipefail
PREFIX=${1:-/opt/forebay-deps}
FFMPEG=9.1 DAV1D=1.5.5 LJT=3.2.1  # (FFmpeg major = the one ffmpeg-sys-next 9.x binds)
JOBS=$(nproc)
case "$(uname -s)" in MINGW* | MSYS*) WIN=1 ;; *) WIN=0 ;; esac
PY=${PYTHON:-python3}
FFMPEG_TOOLCHAIN=()
if [ "$WIN" = 1 ]; then
    # MSVC: cl / link first on PATH (MSYS2's own `link` would shadow MSVC's), FFmpeg's MSVC toolchain, and
    # native paths for the native tools (meson, cmake).
    export PATH="$(dirname "$(command -v cl)"):$PATH"
    FFMPEG_TOOLCHAIN=(--toolchain=msvc)
    PREFIX=$(cygpath -m "$PREFIX")
fi
STAMP="$PREFIX/.forebay-deps-4-$FFMPEG-$DAV1D-$LJT"  # (bump the leading number when this script changes)
if [ -e "$STAMP" ]; then echo "deps already in $PREFIX ($STAMP)"; exit 0; fi  # (a cached prefix)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
command -v dnf >/dev/null && dnf install -y -q nasm cmake ninja-build python3-pip clang-devel >/dev/null
"$PY" -m pip install -q meson  # (the container's system pip; on Windows the build's Python)
if [ "$WIN" = 1 ] && ! command -v ninja >/dev/null; then "$PY" -m pip install -q ninja; fi
export PKG_CONFIG_PATH=$PREFIX/lib/pkgconfig:$PREFIX/lib64/pkgconfig
# (Windows: MSYS2's pkgconf reads ':'-separated POSIX paths; C:/... would split at the drive letter)
[ "$WIN" = 1 ] && PKG_CONFIG_PATH=$(cygpath -u "$PREFIX/lib/pkgconfig"):$(cygpath -u "$PREFIX/lib64/pkgconfig")

curl -sSfL "https://downloads.videolan.org/pub/videolan/dav1d/$DAV1D/dav1d-$DAV1D.tar.xz" | tar xJ
meson setup "dav1d-$DAV1D/build" "dav1d-$DAV1D" --prefix="$PREFIX" --libdir=lib --buildtype=release \
    -Denable_tools=false -Denable_tests=false -Ddefault_library=shared
ninja -C "dav1d-$DAV1D/build" install

curl -sSfL "https://ffmpeg.org/releases/ffmpeg-$FFMPEG.tar.xz" | tar xJ
(cd "ffmpeg-$FFMPEG" && ./configure "${FFMPEG_TOOLCHAIN[@]}" --prefix="$PREFIX" --libdir="$PREFIX/lib" \
    --enable-shared --disable-static \
    --disable-gpl --disable-nonfree --disable-autodetect --disable-programs --disable-doc --disable-everything \
    --disable-avformat --disable-avdevice --disable-avfilter --disable-swscale --disable-swresample \
    --enable-avcodec --enable-avutil --enable-libdav1d \
    --enable-decoder=h264,hevc,libdav1d --enable-parser=h264,hevc,av1 \
    --enable-bsf=h264_mp4toannexb,hevc_mp4toannexb --enable-pic \
    && make -j"$JOBS" && make install)
# (MSVC: FFmpeg installs its import libraries next to the DLLs; linkers look in lib/)
if [ "$WIN" = 1 ]; then mv "$PREFIX"/bin/av*.lib "$PREFIX/lib/"; fi

curl -sSfL "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/$LJT/libjpeg-turbo-$LJT.tar.gz" | tar xz
cmake -S "libjpeg-turbo-$LJT" -B ljt -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_STATIC=OFF
cmake --build ljt && cmake --install ljt

# The licence check of the result (ci/release/check_wheel.py rejects GPL libraries in a wheel).
grep -q "LGPL version 2.1" <("$PREFIX/bin/ffmpeg" -L 2>/dev/null || true) || \
    grep -q '#define FFMPEG_LICENSE "LGPL version 2.1 or later"' "$WORK/ffmpeg-$FFMPEG/config.h"
# The licences the wheel must carry with these libraries (LGPL-2.1 for FFmpeg: the licence text, and where the
# exact source is: the release tarball named here, configured as above).
L="$PREFIX/licenses"
mkdir -p "$L"
cp "ffmpeg-$FFMPEG/COPYING.LGPLv2.1" "$L/FFmpeg-LGPL-2.1.txt"
cp "dav1d-$DAV1D/COPYING" "$L/dav1d-BSD-2-Clause.txt"
cp "libjpeg-turbo-$LJT/LICENSE.md" "$L/libjpeg-turbo-LICENSE.md"
cat > "$L/README.txt" <<NOTE
forebay's wheels bundle these libraries (Linux: in forebay.libs; Windows: next to the extension), unmodified, built
from the upstream release sources:

- FFmpeg $FFMPEG (libavcodec, libavutil), LGPL-2.1-or-later: https://ffmpeg.org/releases/ffmpeg-$FFMPEG.tar.xz
  configured with: --disable-gpl --disable-nonfree --disable-autodetect --disable-everything --enable-libdav1d
  --enable-decoder=h264,hevc,libdav1d --enable-parser=h264,hevc,av1 (see ci/release/build-deps.sh in the
  forebay repository). The libraries are dynamically linked and may be replaced.
- dav1d $DAV1D, BSD-2-Clause: https://downloads.videolan.org/pub/videolan/dav1d/$DAV1D/dav1d-$DAV1D.tar.xz
- libjpeg-turbo $LJT, IJG / BSD-3-Clause / zlib: https://github.com/libjpeg-turbo/libjpeg-turbo/releases/tag/$LJT
NOTE
touch "$STAMP"
echo "deps in $PREFIX:"; if [ "$WIN" = 1 ]; then ls "$PREFIX/bin"/*.dll; else ls "$PREFIX/lib"/*.so*; fi
