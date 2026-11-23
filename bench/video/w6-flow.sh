#!/usr/bin/env bash
# W6: optical flow, MPI-Sintel training (clean + final, 2082 pairs), SEA-RAFT / RAFT Sintel stage:
# crop 368x768, scale (-0.2, 0.6), batch 6. Baseline: RAFT FlowAugmentor + PIL/.flo reads in 10
# DataLoader workers. forebay: raw tensors (img1, img2, flow) via the tensor lane + the same
# augmentation on the GPU (per sample, and batched), timed as part of the loader. L0 (warm).
set -u
cd ~/git/forebay/bench/loadbench
P=~/.cache/claude-scratch/lb-main/bin/python
S=~/.cache/claude-scratch/datasets/flow/sintel
OUT=${OUT:-~/.cache/claude-scratch/loadbench/w6-flow.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
../pause-downloads.sh stop >/dev/null
run() { LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches ${4:-100} --warmup 5 --tag $1 >>"$LOGDIR/$1.log" 2>&1 || echo "FAIL $1 (log: $LOGDIR/$1.log)"; }
warm() { find "$@" -type f -exec cat {} + >/dev/null; }
for rep in 1 2; do
  warm $S/training
  run W6-raft-w10 flow.raft "{\"root\":\"$S\",\"workers\":10}"
  warm $S/lance-raw
  run W6-fb-raw-batched flow.forebay_raw "{\"uri\":\"$S/lance-raw\",\"batched\":true}"
  run W6-fb-raw-persample flow.forebay_raw "{\"uri\":\"$S/lance-raw\",\"batched\":false}"
done
../pause-downloads.sh cont >/dev/null
echo DONE
