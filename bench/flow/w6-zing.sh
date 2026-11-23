#!/usr/bin/env bash
# W6 flow: the same exact pipeline with frames as PNG vs Zing (convert_flow_png.py --frames zing).
# Load-only and with GPU RAFT augmentation. Cache hygiene.
set -u
cd ~/git/forebay/bench/loadbench
P=~/.cache/claude-scratch/lb-main/bin/python
DS=~/.cache/claude-scratch/datasets
S=$DS/flow/sintel
OUT=${OUT:-~/.cache/claude-scratch/loadbench/w6-zing.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
../pause-downloads.sh stop >/dev/null
warm() { $P -m loadbench.cache warm "$@" --evict $DS || echo "WARN not resident: $*"; }
run() { LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches ${4:-400} --warmup 5 --tag $1 >>"$LOGDIR/$1.log" 2>&1 || echo "FAIL $1 (log: $LOGDIR/$1.log)"; }
for rep in 1 2; do
  for f in png zing; do
    fmt=auto; [ $f = zing ] && fmt=zing
    warm $S/lance-$f
    run W6-$f-loadonly flow.forebay_png "{\"uri\":\"$S/lance-$f\",\"augment\":false,\"format\":\"$fmt\"}"
    run W6-$f-aug flow.forebay_png "{\"uri\":\"$S/lance-$f\",\"format\":\"$fmt\"}"
  done
done
../pause-downloads.sh cont >/dev/null
echo DONE
