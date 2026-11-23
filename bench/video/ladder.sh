#!/usr/bin/env bash
# K400 video ladder (L0: page cache warm), through Python, 16 frames x stride 4 at 224 (VideoMAE V2
# fine-tune sampling), batch 16. From "your current loader" (VideoMAE V2's decord path) and forebay
# on the same plain folder, up the rungs pipe.explain() recommends, to forebay's best. Each forebay
# record carries the explain() findings. Data: bench/video/prep-k400.sh. Two interleaved repeats.
set -u
cd ~/git/forebay/bench/loadbench
P=~/.cache/claude-scratch/lb-main/bin/python
D=~/.cache/claude-scratch/datasets/k400
OUT=${OUT:-~/.cache/claude-scratch/loadbench/video-ladder.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
N=${N:-40}
../pause-downloads.sh stop >/dev/null
warm() { find "$@" -type f -exec cat {} + > /dev/null; }
run() { # tag loader cfg [step_ms]
  LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches $N --warmup 5 --step-ms ${4:-0} --tag $1 \
    >/dev/null 2>&1 || echo "FAIL $1"
}
fb() { echo "{\"uri\":\"$1\",\"kind\":\"$2\",\"sessions\":$3,\"align\":\"$4\",\"cold_index\":${5:-false}}"; }
for rep in 1 2; do
  warm $D/val $D/val320 $D/val320g05 $D/lance
  # Rung 0: your loader, and forebay pointed at the same folder (first epoch: indexes built on the fly).
  run B0-videomae-raw videos.videomae "{\"root\":\"$D/val\"}"
  run F1-folder-cold-1s forebay_videos.forebay "$(fb $D/val folder 1 random true)"
  # Rung 2: second epoch (index cache), forebay defaults (3 sessions).
  run F2-folder-warm forebay_videos.forebay "$(fb $D/val folder 3 random)"
  # Rung 3: keyframe-aligned starts.
  run F3-folder-kf forebay_videos.forebay "$(fb $D/val folder 3 keyframe)"
  # Rung 4: ingested (Lance + manifest).
  run F4-lance-kf forebay_videos.forebay "$(fb $D/lance/val lance 3 keyframe)"
  # Rung 5: the usual preprocessed K400 (short side 320, long GOPs), and with 0.5 s GOPs.
  run F5-lance320 forebay_videos.forebay "$(fb $D/lance/val320 lance 3 random)"
  run F5-lance320-kf forebay_videos.forebay "$(fb $D/lance/val320 lance 3 keyframe)"
  run F6-lance320g05 forebay_videos.forebay "$(fb $D/lance/val320g05 lance 3 random)"
  run F6-lance320g05-kf forebay_videos.forebay "$(fb $D/lance/val320g05 lance 3 keyframe)"
  # Baselines on the same re-encoded data.
  run B1-videomae-320 videos.videomae "{\"root\":\"$D/val320\"}"
  run B2-videomae-320g05 videos.videomae "{\"root\":\"$D/val320g05\"}"
  run B3-torchcodec-cpu-320 videos.torchcodec_cpu "{\"root\":\"$D/val320\"}"
  run B4-torchcodec-cuda-320 videos.torchcodec_cuda "{\"root\":\"$D/val320\"}"
  run B5-videomae-aug-320 videos.videomae "{\"root\":\"$D/val320\",\"augment\":true}"
done
# Cost at a fixed pace (16 clips/s: one 16-clip batch per second).
run P-videomae-320 videos.videomae "{\"root\":\"$D/val320\"}" 1000
run P-forebay-320g05 forebay_videos.forebay "$(fb $D/lance/val320g05 lance 3 random)" 1000
../pause-downloads.sh cont >/dev/null
echo DONE
