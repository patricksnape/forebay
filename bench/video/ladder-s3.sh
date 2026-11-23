#!/usr/bin/env bash
# K400 video ladder at L2: rustfs on localhost with 20 ms netem delay, the same 320p / 0.5 s GOP
# videos as a plain S3 folder (one object per video) and as Lance + manifest. 16x4 clips, batch 16.
set -u
cd ~/git/forebay/bench/loadbench
export AWS_ACCESS_KEY_ID=spike AWS_SECRET_ACCESS_KEY=spikespike AWS_DEFAULT_REGION=us-east-1 AWS_ALLOW_HTTP=true
P=~/.cache/claude-scratch/lb-main/bin/python
E=http://localhost:9000
OUT=${OUT:-~/.cache/claude-scratch/loadbench/video-ladder-s3.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
N=${N:-40}
../pause-downloads.sh stop >/dev/null
run() { # tag loader cfg
  LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches $N --warmup 5 --tag $1 >>"$LOGDIR/$1.log" 2>&1 || echo "FAIL $1 (log: $LOGDIR/$1.log)"
}
fb() { echo "{\"uri\":\"$1\",\"kind\":\"$2\",\"align\":\"$3\",\"endpoint\":\"$E\",\"cold_index\":${4:-false},\"lookahead\":${5:-32}}"; }
for rep in 1 2; do
  run S-B-videomae-s3folder videos.videomae "{\"root\":\"s3://bench/k400/val320g05\",\"endpoint\":\"$E\"}"
  run S-F1-folder-cold forebay_videos.forebay "$(fb s3://bench/k400/val320g05 folder random true)"
  run S-F2-folder-warm forebay_videos.forebay "$(fb s3://bench/k400/val320g05 folder random)"
  run S-F3-lance forebay_videos.forebay "$(fb s3://bench/k400/val320g05.lance lance random)"
  run S-F4-lance-kf forebay_videos.forebay "$(fb s3://bench/k400/val320g05.lance lance keyframe)"
  run S-F5-lance-kf-la128 forebay_videos.forebay "$(fb s3://bench/k400/val320g05.lance lance keyframe false 128)"
done
../pause-downloads.sh cont >/dev/null
echo DONE
