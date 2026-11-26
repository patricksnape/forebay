#!/bin/bash
# Release wheel with the Triton kernels' baseline PTX embedded (two passes): build + install the
# wheel, compile the baseline with its Triton (sm_75; the driver compiles it forward), rebuild with
# FOREBAY_TRITON_BASELINE pointing at it. Usage: tools/build_wheel.sh PYTHON [maturin args...]
set -euo pipefail
PY=${1:?usage: tools/build_wheel.sh PYTHON [maturin args]}; shift
cd "$(dirname "$0")/../python"
maturin build --release --features cuda -i "$PY" "$@"
"$PY" -m pip install --force-reinstall --no-deps ../target/wheels/forebay-*.whl
BASE=$(mktemp -d)
trap 'rm -rf "$BASE"' EXIT
"$PY" -m forebay.kernels.aot --baseline "$BASE"
touch src/lib.rs
FOREBAY_TRITON_BASELINE="$BASE" maturin build --release --features cuda -i "$PY" "$@"
echo "wheel with $(ls "$BASE"/*.ptx | wc -l) baseline kernels: $(ls ../target/wheels/forebay-*.whl)"
