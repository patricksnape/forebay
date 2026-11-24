#!/usr/bin/env bash
# W6 flow: the same exact pipeline with PNG frames + shuffle-zstd flow (CPU) vs FBZC frames + FBZC
# flow (convert_flow_png.py --frames fbzc --flow fbzc), decompressed on the GPU (nvCOMP) or the CPU.
# Load-only and with GPU RAFT augmentation. Cache hygiene.
set -u
cd ~/git/forebay/bench/loadbench
P=~/.cache/claude-scratch/lb-main/bin/python
DS=~/.cache/claude-scratch/datasets
S=$DS/flow/sintel
OUT=${OUT:-~/.cache/claude-scratch/loadbench/w6-fbzc.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
../pause-downloads.sh stop >/dev/null
warm() { $P -m loadbench.cache warm "$@" --evict $DS || echo "WARN not resident: $*"; }
run() { LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches ${4:-400} --warmup 5 --tag $1 >>"$LOGDIR/$1.log" 2>&1 || echo "FAIL $1 (log: $LOGDIR/$1.log)"; }
for rep in 1 2; do
  warm $S/lance-png
  run W6-png-loadonly flow.forebay_png "{\"uri\":\"$S/lance-png\",\"augment\":false}"
  run W6-png-aug flow.forebay_png "{\"uri\":\"$S/lance-png\"}"
  warm $S/lance-fbzc
  for dec in gpu cpu; do
    c="\"uri\":\"$S/lance-fbzc\",\"format\":\"fbzc\",\"flow_codec\":\"fbzc\",\"decompress\":\"$dec\""
    run W6-fbzc-$dec-loadonly flow.forebay_png "{$c,\"augment\":false}"
    run W6-fbzc-$dec-aug flow.forebay_png "{$c}"
  done
done
../pause-downloads.sh cont >/dev/null
echo DONE
