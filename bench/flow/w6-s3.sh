#!/usr/bin/env bash
# W6 flow from S3 (L2): rustfs on localhost with 20 ms netem, the Sintel PNG and FBZC Lance sets uploaded
# as built locally (bench/sync/s3_put_dir.py; the manifest's object paths rebase onto the S3 prefix).
# Load-only and with the fused GPU RAFT augmentation; lookahead 4 (default) and 32, io_limit 64. rustfs
# serves from its own page cache; its envelope here is ~0.7 GB/s for ~1 MiB reads (results-m3 sweep).
set -u
cd ~/git/forebay/bench/loadbench
export AWS_ACCESS_KEY_ID=spike AWS_SECRET_ACCESS_KEY=spikespike AWS_DEFAULT_REGION=us-east-1 AWS_ALLOW_HTTP=true
P=~/.cache/claude-scratch/lb-main/bin/python
DS=~/.cache/claude-scratch/datasets/flow/sintel
E=http://localhost:9000
OUT=${OUT:-~/.cache/claude-scratch/loadbench/w6-s3.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
../pause-downloads.sh stop >/dev/null
run() { LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches ${4:-300} --warmup 5 --tag $1 >>"$LOGDIR/$1.log" 2>&1 || echo "FAIL $1 (log: $LOGDIR/$1.log)"; }
cfg() { fc=shuffle-zstd; [ $2 = fbzc ] && fc=fbzc; echo "{\"uri\":\"s3://bench/flow/sintel/lance-$1\",\"endpoint\":\"$E\",\"units\":\"$DS/lance-$1/units.json\",\"format\":\"$2\",\"flow_codec\":\"$fc\",\"augment\":$3,\"lookahead\":$4,\"io_limit\":64}"; }
for rep in 1 2; do
  for f in png fbzc; do
    fmt=auto; [ $f = fbzc ] && fmt=fbzc
    for la in 4 32; do
      run S-W6-$f-loadonly-la$la flow.forebay_png "$(cfg $f $fmt false $la)"
      run S-W6-$f-aug-la$la flow.forebay_png "$(cfg $f $fmt true $la)"
    done
  done
done
../pause-downloads.sh cont >/dev/null
echo DONE
