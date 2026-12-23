#!/bin/bash
# cibuildwheel before-all (Linux, once per manylinux_2_28 container; the repository is at /project):
#   1. forebay's native dependencies from source (build-deps.sh: LGPL FFmpeg with only forebay's decoders, dav1d,
#      libjpeg-turbo), plus their licence texts into the package (forebay/_bundled_licenses: the wheel ships them);
#   2. the CUDA toolkit's build-time parts only: nvcc (cudarc's version detection), the NVTX and NVRTC headers.
#      CUDA itself (driver, NVDEC, nvJPEG, nvCOMP) is loaded at run time: the wheel needs a driver, not a toolkit;
#   3. Rust (rustup, stable) and protoc (Lance's build scripts compile protobuf schemas; the image has none);
#   4. the built-in Triton kernels compiled to compute 7.5 PTX (no GPU needed; PTX does not depend on the host),
#      into $FOREBAY_TRITON_BASELINE for the wheel build to embed, unless it holds them already (the release
#      workflow's triton-baseline job compiles them once for every wheel): a quick unoptimised build of forebay
#      compiles them, and they also go into the output dir as triton-baseline.tar.gz.
# Environment for the build itself: [tool.cibuildwheel.linux.environment] in python/pyproject.toml.
set -euo pipefail
PROJECT=${1:-/project}
CUDA_VERSION=${CUDA_VERSION:-12-8}

# (The release workflow caches the built prefix. cibuildwheel copies the project into the container, so a cached
# prefix arrives as $PROJECT/.cache/forebay-deps-linux-<arch> and is copied into /opt, where build-deps.sh skips it
# by its stamp; the prefix leaves as /output/forebay-deps-linux-<arch>.tar.gz, which cibuildwheel copies to the
# host's output dir for the workflow to cache.)
ARCH=$(uname -m)
if [ -d "$PROJECT/.cache/forebay-deps-linux-$ARCH" ]; then
    mkdir -p /opt/forebay-deps && cp -a "$PROJECT/.cache/forebay-deps-linux-$ARCH/." /opt/forebay-deps/
fi
"$PROJECT/ci/release/build-deps.sh" /opt/forebay-deps
mkdir -p /output && tar -C /opt/forebay-deps -czf "/output/forebay-deps-linux-$ARCH.tar.gz" .
mkdir -p "$PROJECT/python/forebay/_bundled_licenses"
cp -R /opt/forebay-deps/licenses/. "$PROJECT/python/forebay/_bundled_licenses/"

case "$(uname -m)" in x86_64) repo=rhel8/x86_64 ;; aarch64) repo=rhel8/sbsa ;; *) echo "unsupported $(uname -m)"; exit 1 ;; esac
dnf config-manager --add-repo "https://developer.download.nvidia.com/compute/cuda/repos/$repo/cuda-rhel8.repo"
dnf install -y -q "cuda-nvcc-$CUDA_VERSION" "cuda-nvtx-$CUDA_VERSION" "cuda-nvrtc-devel-$CUDA_VERSION" \
    "cuda-cudart-devel-$CUDA_VERSION"

# (downloads retried as whole attempts: the image's curl 7.61 has no --retry-all-errors)
fetch() { local i; for i in 1 2 3 4 5; do curl -sSfL -o "$2" "$1" && return 0; sleep 10; done; return 1; }
fetch https://sh.rustup.rs /tmp/rustup.sh && sh /tmp/rustup.sh -y --profile minimal
PROTOC_VERSION=${PROTOC_VERSION:-29.3}
case "$(uname -m)" in x86_64) parch=x86_64 ;; aarch64) parch=aarch_64 ;; esac
fetch "https://github.com/protocolbuffers/protobuf/releases/download/v${PROTOC_VERSION}/protoc-${PROTOC_VERSION}-linux-${parch}.zip" \
    /tmp/protoc.zip
mkdir -p /opt/protoc && (cd /opt/protoc && python3 -m zipfile -e /tmp/protoc.zip .) && chmod +x /opt/protoc/bin/protoc

# 4. The kernels' baseline: build and install a first forebay (without a baseline, unoptimised: the PTX comes from
#    Triton, not from the extension), compile the kernels with Triton.
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:/opt/protoc/bin:$PATH" PROTOC=/opt/protoc/bin/protoc \
    CUDA_PATH=/usr/local/cuda \
    PKG_CONFIG_PATH=/opt/forebay-deps/lib/pkgconfig LD_LIBRARY_PATH=/opt/forebay-deps/lib
BASELINE=${FOREBAY_TRITON_BASELINE:-$PROJECT/.triton-baseline}
if compgen -G "$BASELINE/*.ptx" > /dev/null; then
    echo "baseline: $(ls "$BASELINE"/*.ptx | wc -l) kernels in $BASELINE (given)"
    exit 0
fi
PY=/opt/python/cp312-cp312/bin/python
"$PY" -m pip install -q "maturin>=1.16,<2" numpy "triton==${TRITON_VERSION:-3.8.0}"
(cd "$PROJECT/python" && env -u FOREBAY_TRITON_BASELINE CARGO_PROFILE_DEV_DEBUG=0 "$PY" -m maturin build \
    --profile dev -i "$PY" --auditwheel skip -o /tmp/forebay-first)
"$PY" -m pip install -q /tmp/forebay-first/forebay-*.whl
(cd / && "$PY" -m forebay kernels compile "$BASELINE" --baseline)
"$PY" -m pip uninstall -q -y forebay
echo "baseline: $(ls "$BASELINE"/*.ptx | wc -l) kernels in $BASELINE"
# For the Windows wheel (PTX does not depend on the host): cibuildwheel copies /output to the host's output dir.
mkdir -p /output && tar -C "$BASELINE" -czf /output/triton-baseline.tar.gz .
