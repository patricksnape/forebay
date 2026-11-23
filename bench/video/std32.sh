#!/usr/bin/env bash
# Standardised clips: 32 consecutive frames (stride 1; ~1.3 s at 25 fps), batch 4 (128 frames per
# batch). 300VW face clips at 256^2 (all layouts) and K400 full frames at 224^2. Reports clips/s; frames/s
# = 32 x clips/s. Quiet machine, rustfs paused, page-cache hygiene. Two repeats.
set -u
cd ~/git/forebay/bench/loadbench
P=~/.cache/claude-scratch/lb-main/bin/python
DS=~/.cache/claude-scratch/datasets
W=$DS/body/w7
K=$DS/k400
OUT=${OUT:-~/.cache/claude-scratch/loadbench/std32.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
../pause-downloads.sh stop >/dev/null
warm() { $P -m loadbench.cache warm "$@" --evict $DS || echo "WARN not resident: $*"; }
run() { LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches ${4:-60} --warmup 5 --tag $1 >>"$LOGDIR/$1.log" 2>&1 || echo "FAIL $1 (log: $LOGDIR/$1.log)"; }
T='"batch":4,"frames":32'
for rep in 1 2; do
  warm $W/frames
  run F-frames-folder-w10 tracking.frames "{\"meta\":\"$W\",\"workers\":10,$T}"
  warm $W/lance
  for m in "nvdec 0" "cpu 10" "hybrid 8"; do set -- $m
    run F-full-$1 tracking.forebay "{\"uri\":\"$W/lance\",\"meta\":\"$W\",\"decode\":\"$1\",\"cpu_threads\":$2,$T}"; done
  warm $W/lance-precrop
  for m in "nvdec 0" "cpu 10" "hybrid 8"; do set -- $m
    run F-precrop-$1 tracking.forebay_precrop "{\"uri\":\"$W/lance-precrop\",\"meta\":\"$W\",\"decode\":\"$1\",\"cpu_threads\":$2,$T}"; done
  warm $W/lance-jpeg
  run F-jpeg-clips10 tracking.forebay_jpeg "{\"uri\":\"$W/lance-jpeg\",\"meta\":\"$W\",\"threads\":10,$T}" 300
  warm $K/val320g05
  run K-videomae-320g05 videos.videomae "{\"root\":\"$K/val320g05\",\"batch\":4,\"frames\":32,\"rate\":1}"
  run K-torchcodec-cpu-320g05 videos.torchcodec_cpu "{\"root\":\"$K/val320g05\",\"batch\":4,\"frames\":32,\"rate\":1}"
  warm $K/lance/val320g05
  for m in "nvdec 0" "cpu 10" "hybrid 8"; do set -- $m
    run K-fb-320g05-$1 forebay_videos.forebay "{\"uri\":\"$K/lance/val320g05\",\"kind\":\"lance\",\"batch\":4,\"frames\":32,\"stride\":1,\"decode\":\"$1\",\"cpu_threads\":$2}"; done
done
../pause-downloads.sh cont >/dev/null
echo DONE
