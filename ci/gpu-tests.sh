#!/usr/bin/env bash
# GPU tests (no GPU runner in CI): run on a CUDA machine before pushing GPU-path changes.
#   ci/gpu-tests.sh PYTHON   (a venv with torch; the forebay wheel is built and installed into it)
# Runs: forebay-gpu / engine tests with FOREBAY_GPU_TESTS=1 (NVDEC bit-exactness, A/V sync, RGB
# kernels), the Python tests with the GPU ones enabled, the Triton flow augmentation check, and the
# FBZC GPU-vs-CPU equivalence on Sintel when those datasets exist.
set -euo pipefail
PY=${1:?usage: ci/gpu-tests.sh PYTHON}
cd "$(dirname "$0")/.."
export FOREBAY_GPU_TESTS=1
(cd python && touch src/lib.rs && maturin build --release --features cuda -i "$PY" -o ../target/wheels-gpu)
"$PY" -m pip install -q --force-reinstall --no-deps "$(ls -t target/wheels-gpu/*.whl | head -1)" 2>/dev/null \
  || ${UV:-uv} pip install -q --python "$PY" --force-reinstall --no-deps "$(ls -t target/wheels-gpu/*.whl | head -1)"
# The Rust tests launch the Triton kernels (the RGB conversion among them) from the baseline PTX, which
# only Python can compile: write it with the installed forebay, and embed it in the test builds.
FOREBAY_TRITON_BASELINE=$PWD/target/triton-baseline
export FOREBAY_TRITON_BASELINE
(cd /tmp && "$PY" -m forebay kernels compile "$FOREBAY_TRITON_BASELINE" --baseline)
cargo test --release -p forebay-gpu -p forebay-runtime -p forebay-tensor -p forebay-tokens -p forebay-audio -p forebay-boxes -p forebay-image -p forebay-video -p forebay-codec
(cd /tmp && "$PY" -m pytest -q "$OLDPWD/python/tests")
if "$PY" -c "import triton" 2>/dev/null; then "$PY" bench/flow/check_aug_triton.py | tail -3; fi
S=${SINTEL:-$HOME/.cache/claude-scratch/datasets/flow/sintel}
if [ -d "$S/lance-fbzc" ] && [ -d "$S/lance-png" ]; then "$PY" bench/flow/check_fbzc_gpu.py "$S" 20; fi
echo "GPU tests passed"
