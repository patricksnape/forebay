#!/usr/bin/env bash
# W7: face tracking clips (300VW, 20 videos, 653 2 s units with face boxes): 8 consecutive frames,
# 256x256 face crops with size/shift jitter (0.1, 0.05), batch 8, landmarks mapped to the crop.
# Baseline: per-frame JPEG folder + cv2 affine crop in 10 workers. forebay: Lance (H.264, 0.5 s GOP)
# + annotated unit spans with boxes (Clips(within=, crop=)), crop in the colour-conversion pass; nvdec / cpu / hybrid. Cache hygiene.
set -u
cd ~/git/forebay/bench/loadbench
P=~/.cache/claude-scratch/lb-main/bin/python
DS=~/.cache/claude-scratch/datasets
W=$DS/body/w7
OUT=${OUT:-~/.cache/claude-scratch/loadbench/w7-tracking.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
../pause-downloads.sh stop >/dev/null
warm() { $P -m loadbench.cache warm "$@" --evict $DS || echo "WARN not resident: $*"; }
run() { LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches ${4:-100} --warmup 5 --tag $1 >>"$LOGDIR/$1.log" 2>&1 || echo "FAIL $1 (log: $LOGDIR/$1.log)"; }
fb() { echo "{\"uri\":\"$W/lance\",\"meta\":\"$W\",\"decode\":\"$1\",\"cpu_threads\":$2}"; }
for rep in 1 2; do
  warm $W/frames
  run W7-frames-w10 tracking.frames "{\"meta\":\"$W\",\"workers\":10}"
  warm $W/lance
  run W7-fb-nvdec tracking.forebay "$(fb nvdec 0)"
  run W7-fb-cpu10 tracking.forebay "$(fb cpu 10)"
  run W7-fb-hybrid8 tracking.forebay "$(fb hybrid 8)"
  warm $W/lance-jpeg
  run W7-fb-jpeg-clips10 tracking.forebay_jpeg "{\"uri\":\"$W/lance-jpeg\",\"meta\":\"$W\",\"threads\":10}"
done
../pause-downloads.sh cont >/dev/null
echo DONE
