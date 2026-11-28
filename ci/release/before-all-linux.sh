#!/bin/bash
# cibuildwheel before-all (Linux, once per manylinux_2_28 container; the repository is at /project):
#   1. forebay's native dependencies from source (build-deps.sh: LGPL FFmpeg with only forebay's decoders, dav1d,
#      libjpeg-turbo), plus their licence texts into the package (forebay/_bundled_licenses: the wheel ships them);
#   2. the CUDA toolkit's build-time parts only: nvcc (cudarc's version detection), the NVTX and NVRTC headers.
#      CUDA itself (driver, NVDEC, nvJPEG, nvCOMP) is loaded at run time: the wheel needs a driver, not a toolkit;
#   3. Rust (rustup, stable).
# Environment for the build itself: [tool.cibuildwheel.linux.environment] in python/pyproject.toml.
set -euo pipefail
PROJECT=${1:-/project}
CUDA_VERSION=${CUDA_VERSION:-12-8}

"$PROJECT/ci/release/build-deps.sh" /opt/forebay-deps
rm -rf "$PROJECT/python/forebay/_bundled_licenses"
cp -r /opt/forebay-deps/licenses "$PROJECT/python/forebay/_bundled_licenses"

case "$(uname -m)" in x86_64) repo=rhel8/x86_64 ;; aarch64) repo=rhel8/sbsa ;; *) echo "unsupported $(uname -m)"; exit 1 ;; esac
dnf config-manager --add-repo "https://developer.download.nvidia.com/compute/cuda/repos/$repo/cuda-rhel8.repo"
dnf install -y -q "cuda-nvcc-$CUDA_VERSION" "cuda-nvtx-$CUDA_VERSION" "cuda-nvrtc-devel-$CUDA_VERSION" \
    "cuda-cudart-devel-$CUDA_VERSION"

curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
