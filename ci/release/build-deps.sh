#!/bin/bash
# Native dependencies of a release wheel, built from source into $PREFIX (Linux: inside the manylinux container,
# AlmaLinux 8, manylinux_2_28; Windows: an MSYS2 bash with the MSVC environment, MSYS2_PATH_TYPE=inherit, see
# ci/release/build-deps-windows.ps1; macOS: with Homebrew's tools, see ci/release/before-all-macos.sh), so the
# wheel bundles only what forebay uses, under permissive / LGPL licences:
#   - dav1d (BSD-2): the AV1 decoder libavcodec wraps;
#   - FFmpeg (LGPL-2.1, --disable-gpl --disable-nonfree): libavcodec + libavutil with only the decoders forebay
#     calls (h264, hevc, libdav1d; mpeg4, vp8, vp9 for re-encoding sources) and their parsers, plus what the
#     in-process NVENC re-encode (forebay-encode) and video indexing (forebay-index) need: libavformat with the
#     mov / matroska / avi / mpegts / flac / wav / mp3 / aac / ogg demuxers (LGPL like the rest; audio is
#     decoded in Rust), the extract_extradata filter (MPEG-4 Part 2 headers in AVI) and the mp4 muxer (files only, no network),
#     libswscale, and the h264_nvenc encoder (NVIDIA's nv-codec-headers, MIT; NVENC itself is the driver's, loaded
#     at run time); no programs, filters, other encoders or devices;
#   - libjpeg-turbo 3 (IJG / BSD-3 / zlib): the CPU JPEG path (turbojpeg-sys needs >= 3.0).
# Usage: ci/release/build-deps.sh [PREFIX]   (default /opt/forebay-deps); then
#   export PKG_CONFIG_PATH=$PREFIX/lib/pkgconfig:$PREFIX/lib64/pkgconfig LD_LIBRARY_PATH=$PREFIX/lib:$PREFIX/lib64
set -euo pipefail
PREFIX=${1:-/opt/forebay-deps}
FFMPEG=9.1 DAV1D=1.5.5 LJT=3.2.1  # (FFmpeg major = the one ffmpeg-sys-next 9.x binds)
NVCODEC=12.0.16.1  # nv-codec-headers: NVENC API 12.0 (any CUDA 12 or 13 driver)
JOBS=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
case "$(uname -s)" in MINGW* | MSYS*) WIN=1 ;; *) WIN=0 ;; esac
# NVENC (NVIDIA's encoder, loaded from the driver at run time) everywhere but macOS, which has no NVIDIA driver.
NVENC=1
[ "$(uname -s)" = Darwin ] && NVENC=0
PY=${PYTHON:-python3}
FFMPEG_TOOLCHAIN=()
if [ "$WIN" = 1 ]; then
    # MSVC: cl / link first on PATH (MSYS2's own `link` would shadow MSVC's), FFmpeg's MSVC toolchain, and
    # native paths for the native tools (meson, cmake).
    export PATH="$(dirname "$(command -v cl)"):$PATH"
    FFMPEG_TOOLCHAIN=(--toolchain=msvc)
    PREFIX=$(cygpath -m "$PREFIX")
fi
# The manylinux container's build tools, before the cached-prefix check below: the wheel build needs clang-devel
# (bindgen, for ffmpeg-sys) even when the prefix comes from a cache.
command -v dnf >/dev/null && dnf install -y -q nasm cmake ninja-build python3-pip clang-devel >/dev/null
STAMP="$PREFIX/.forebay-deps-7-$FFMPEG-$DAV1D-$LJT-$NVCODEC"  # (bump the leading number when this script changes)
if [ -e "$STAMP" ]; then echo "deps already in $PREFIX ($STAMP)"; exit 0; fi  # (a cached prefix)
WORK=$(mktemp -d)
trap 'rm -rf -- "${WORK:?}"' EXIT  # (WORK: mktemp's directory, never empty)
cd "$WORK"
command -v meson >/dev/null || "$PY" -m pip install -q meson  # (the container's / the build's Python)
if [ "$WIN" = 1 ] && ! command -v ninja >/dev/null; then "$PY" -m pip install -q ninja; fi
export PKG_CONFIG_PATH=$PREFIX/lib/pkgconfig:$PREFIX/lib64/pkgconfig
# (Windows: MSYS2's pkgconf reads ':'-separated POSIX paths; C:/... would split at the drive letter)
[ "$WIN" = 1 ] && PKG_CONFIG_PATH=$(cygpath -u "$PREFIX/lib/pkgconfig"):$(cygpath -u "$PREFIX/lib64/pkgconfig")

# fetch URL FILE: download with retries (whole attempts, so a failed one cannot leave a partial file behind;
# curl's own --retry-all-errors needs curl 7.71, newer than the manylinux_2_28 image's).
fetch() {
    local i
    for i in 1 2 3 4 5; do
        curl -sSfL -o "$2" "$1" && return 0
        echo "download failed ($i/5): $1" >&2
        sleep 10
    done
    return 1
}

fetch "https://downloads.videolan.org/pub/videolan/dav1d/$DAV1D/dav1d-$DAV1D.tar.xz" dav1d.tar.xz && tar xJf dav1d.tar.xz
meson setup "dav1d-$DAV1D/build" "dav1d-$DAV1D" --prefix="$PREFIX" --libdir=lib --buildtype=release \
    -Denable_tools=false -Denable_tests=false -Ddefault_library=shared
ninja -C "dav1d-$DAV1D/build" install

FFMPEG_NVENC=()
if [ "$NVENC" = 1 ]; then
    fetch "https://github.com/FFmpeg/nv-codec-headers/releases/download/n$NVCODEC/nv-codec-headers-$NVCODEC.tar.gz" \
        nv-codec-headers.tar.gz && tar xzf nv-codec-headers.tar.gz
    make -C "nv-codec-headers-$NVCODEC" install PREFIX="$PREFIX" >/dev/null
    FFMPEG_NVENC=(--enable-ffnvcodec --enable-nvenc --enable-encoder=h264_nvenc)
fi

fetch "https://ffmpeg.org/releases/ffmpeg-$FFMPEG.tar.xz" ffmpeg.tar.xz && tar xJf ffmpeg.tar.xz
(cd "ffmpeg-$FFMPEG" && ./configure ${FFMPEG_TOOLCHAIN[@]+"${FFMPEG_TOOLCHAIN[@]}"} --prefix="$PREFIX" --libdir="$PREFIX/lib" \
    --enable-shared --disable-static \
    --disable-gpl --disable-nonfree --disable-autodetect --disable-programs --disable-doc --disable-everything \
    --disable-avdevice --disable-avfilter --disable-swresample --disable-network \
    --enable-avcodec --enable-avutil --enable-avformat --enable-swscale --enable-libdav1d \
    --enable-decoder=h264,hevc,libdav1d,mpeg4,vp8,vp9 --enable-parser=h264,hevc,av1,mpeg4video,vp8,vp9 \
    --enable-bsf=h264_mp4toannexb,hevc_mp4toannexb,aac_adtstoasc,extract_extradata \
    --enable-protocol=file --enable-demuxer=mov,matroska,avi,flac,mpegts,wav,mp3,aac,ogg --enable-muxer=mp4 \
    ${FFMPEG_NVENC[@]+"${FFMPEG_NVENC[@]}"} --enable-pic \
    && make -j"$JOBS" && make install)
# (MSVC: FFmpeg installs its import libraries next to the DLLs; linkers look in lib/)
if [ "$WIN" = 1 ]; then mv "$PREFIX"/bin/av*.lib "$PREFIX"/bin/sw*.lib "$PREFIX/lib/"; fi

fetch "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/$LJT/libjpeg-turbo-$LJT.tar.gz" ljt.tar.gz \
    && tar xzf ljt.tar.gz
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
# (nv-codec-headers' MIT notice is the leading comment of its headers)
if [ "$NVENC" = 1 ]; then
    sed -n '1,/\*\//p' "nv-codec-headers-$NVCODEC/include/ffnvcodec/nvEncodeAPI.h" > "$L/nv-codec-headers-MIT.txt"
    grep -q "Permission is hereby granted" "$L/nv-codec-headers-MIT.txt"
fi
cat > "$L/README.txt" <<NOTE
forebay's wheels bundle these libraries (Linux, Windows: in forebay.libs; macOS: forebay/.dylibs), unmodified, built
from the upstream release sources:

- FFmpeg $FFMPEG (libavcodec, libavutil, libavformat, libswscale), LGPL-2.1-or-later:
  https://ffmpeg.org/releases/ffmpeg-$FFMPEG.tar.xz configured with: --disable-gpl --disable-nonfree
  --disable-autodetect --disable-everything --enable-libdav1d --enable-decoder=h264,hevc,libdav1d,mpeg4,vp8,vp9
  --enable-demuxer=mov,matroska,avi,flac,mpegts,wav,mp3,aac,ogg --enable-muxer=mp4 --enable-nvenc --enable-encoder=h264_nvenc (see
  ci/release/build-deps.sh in the forebay repository). The libraries are dynamically linked and may be replaced.
- nv-codec-headers $NVCODEC (MIT, headers only, compiled into FFmpeg):
  https://github.com/FFmpeg/nv-codec-headers/releases/tag/n$NVCODEC
- dav1d $DAV1D, BSD-2-Clause: https://downloads.videolan.org/pub/videolan/dav1d/$DAV1D/dav1d-$DAV1D.tar.xz
- libjpeg-turbo $LJT, IJG / BSD-3-Clause / zlib: https://github.com/libjpeg-turbo/libjpeg-turbo/releases/tag/$LJT
NOTE
touch "$STAMP"
# (one platform's libraries only: a glob that matches nothing makes ls exit 2, which set -e turns into a failed build)
echo "deps in $PREFIX:"
if [ "$WIN" = 1 ]; then ls "$PREFIX/bin"/*.dll
elif [ "$(uname)" = Darwin ]; then ls "$PREFIX/lib"/*.dylib
else ls "$PREFIX/lib"/*.so*; fi
