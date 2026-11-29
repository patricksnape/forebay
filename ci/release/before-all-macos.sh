#!/bin/bash
# cibuildwheel before-all (macOS arm64): Homebrew's build tools (protoc for Lance's build scripts; meson, ninja,
# nasm, cmake, pkgconf for the native dependencies), then forebay's native dependencies from source
# (build-deps.sh: LGPL FFmpeg with only forebay's decoders, no NVENC; dav1d; libjpeg-turbo) into $PREFIX, plus
# their licence texts into the package (forebay/_bundled_licenses: the wheel ships them). macOS has no NVIDIA
# driver: the wheel runs forebay's CPU paths.
# Environment for the build itself: [tool.cibuildwheel.macos.environment] in python/pyproject.toml.
set -euo pipefail
PROJECT=${1:-$PWD}
PREFIX=${FOREBAY_DEPS:-$HOME/forebay-deps}
brew install protobuf meson ninja nasm cmake pkgconf
"$PROJECT/ci/release/build-deps.sh" "$PREFIX"
mkdir -p "$PROJECT/python/forebay/_bundled_licenses"
cp -R "$PREFIX/licenses/." "$PROJECT/python/forebay/_bundled_licenses/"
