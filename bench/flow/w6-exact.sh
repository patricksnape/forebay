#!/usr/bin/env bash
# W6 flow, exact storage: RAFT's own FlowAugmentor (CPU, 10 workers) on the PNG + .flo files vs forebay
# on raw tensors (13 GB) and on PNG frames + shuffle-zstd flow (3.3 GB), GPU augmentation, plus forebay
# load-only rates. Sintel clean+final, crop 368x768, scale (-0.2, 0.6), batch 6. Cache hygiene.
set -u
cd ~/git/forebay/bench/loadbench
P=~/.cache/claude-scratch/lb-main/bin/python
DS=~/.cache/claude-scratch/datasets
S=$DS/flow/sintel
OUT=${OUT:-~/.cache/claude-scratch/loadbench/w6-exact.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
../pause-downloads.sh stop >/dev/null
warm() { $P -m loadbench.cache warm "$@" --evict $DS || echo "WARN not resident: $*"; }
run() { LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches ${4:-200} --warmup 5 --tag $1 >>"$LOGDIR/$1.log" 2>&1 || echo "FAIL $1 (log: $LOGDIR/$1.log)"; }
for rep in 1 2; do
  warm $S/training
  run W6-raft-canonical-w10 flow.raft "{\"root\":\"$S\",\"workers\":10}" 100
  warm $S/lance-png
  run W6-fb-png-aug flow.forebay_png "{\"uri\":\"$S/lance-png\"}"
  run W6-fb-png-loadonly flow.forebay_png "{\"uri\":\"$S/lance-png\",\"augment\":false}"
  if [ -d $S/lance-raw ]; then  # 13 GB raw tensors (not kept by default: convert_flow.py rebuilds it)
    warm $S/lance-raw
    run W6-fb-raw-aug flow.forebay_raw "{\"uri\":\"$S/lance-raw\",\"batched\":true}"
  fi
done
../pause-downloads.sh cont >/dev/null
echo DONE
