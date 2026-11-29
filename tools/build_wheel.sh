#!/bin/bash
# Release wheel with the Triton kernels' baseline PTX embedded (two passes): build + install a first wheel,
# compile the baseline with its Triton (sm_75; the driver compiles it forward; no GPU needed), rebuild with
# FOREBAY_TRITON_BASELINE pointing at it. The extra maturin args (e.g. --strip --out DIR) apply to the second
# build, the wheel to ship. Usage: tools/build_wheel.sh PYTHON [maturin args...]
set -euo pipefail
PY=${1:?usage: tools/build_wheel.sh PYTHON [maturin args]}; shift
cd "$(dirname "$0")/../python"
FIRST=$(mktemp -d)
BASE=$(mktemp -d)
trap 'rm -rf "$FIRST" "$BASE"' EXIT
maturin build --profile wheel --features cuda -i "$PY" --out "$FIRST"
"$PY" -m pip install --force-reinstall --no-deps "$FIRST"/forebay-*.whl
(cd / && "$PY" -m forebay.kernels.aot --baseline "$BASE")  # (not from python/: the source tree has no extension)
touch src/lib.rs
FOREBAY_TRITON_BASELINE="$BASE" maturin build --profile wheel --features cuda -i "$PY" "$@"
echo "wheel with $(ls "$BASE"/*.ptx | wc -l) baseline kernels"
