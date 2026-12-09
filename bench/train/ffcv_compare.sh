#!/bin/bash
# forebay vs FFCV vs the torch DataLoader on one GPU, the loader alone (bench/train/multigpu.py), ImageNet-500 at
# 160 px, batch 256, the whole machine. Each loader's data is read into the page cache first and its runs go back to
# back (alternating datasets evicts pages and the kernel's reclaim slowed the next run, forebay's most).
#
#   bench/train/ffcv_compare.sh OUT FOREBAY_PY FFCV_PY DATA_ROOT
#
# DATA_ROOT holds in500/train/folder (the ImageFolder), zoo/in500-index (forebay's index of it),
# zoo/in500-mg160-primed (forebay.priming.prime_for of the 160 px pipeline), and two FFCV betons written by
# bench/loadbench/loadbench/convert_ffcv.py: zoo/ffcv/in500-jpg500.beton (--max-res 500 --compress 1.0: JPEG only,
# like the source) and zoo/ffcv/in500-p50-256.beton (--max-res 256 --compress 0.5: half raw pixels, FFCV's speed
# recipe at about the training size).
set -e
OUT=$1; FB=$2; FF=$3; D=$4; cd "$(dirname "$0")/../.."
C="--batch 256 --res 160 --steps 300 --warmup 30 --arch none --gpu-ids 0 --cores $(nproc)"
warm() { find "$@" -type f -print0 | xargs -0 -P 8 -n 200 cat > /dev/null; sleep 20; }
run() { local py=$1 name=$2; shift 2
  for r in 1 2 3; do "$py" bench/train/multigpu.py run $C "$@" --out "$OUT/$name-r$r" | grep img/s | sed "s|^|$name r$r: |"; done; }
warm "$D/in500/train/folder"
run "$FB" forebay --loader forebay --index "$D/zoo/in500-index"
run "$FB" torch --loader torch --folder "$D/in500/train/folder"
warm "$D/zoo/in500-mg160-primed"
run "$FB" forebay_primed --loader forebay_primed --index "$D/zoo/in500-index" --primed "$D/zoo/in500-mg160-primed"
warm "$D/zoo/ffcv/in500-jpg500.beton"
run "$FF" ffcv_jpg500 --loader ffcv --beton "$D/zoo/ffcv/in500-jpg500.beton"
warm "$D/zoo/ffcv/in500-p50-256.beton"
run "$FF" ffcv_p50_256 --loader ffcv --beton "$D/zoo/ffcv/in500-p50-256.beton"
