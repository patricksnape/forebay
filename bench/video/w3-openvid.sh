#!/usr/bin/env bash
# W3: OpenVid (text-to-video) clips, Open-Sora 2.0 stage-1 shape: 33 frames, interval 1, 256px aspect
# buckets, batch 12. Baseline: Open-Sora's read_video_av path (whole video -> RGB with PyAV) with a
# bucket batch sampler, 4 workers (10 needs ~14 GB PSS: over this machine's memory budget).
# Then forebay nvdec / cpu / hybrid on Lance and the plain folder. Also reruns the K400 decode-mode rows.
set -u
cd ~/git/forebay/bench/loadbench
P=~/.cache/claude-scratch/lb-main/bin/python
O=~/.cache/claude-scratch/datasets/openvid
K=~/.cache/claude-scratch/datasets/k400
OUT=${OUT:-~/.cache/claude-scratch/loadbench/w3-openvid.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
B='[[256,256],[192,336],[336,192]]'
../pause-downloads.sh stop >/dev/null
run() { LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches ${4:-40} --warmup 3 --tag $1 >>"$LOGDIR/$1.log" 2>&1 || echo "FAIL $1 (log: $LOGDIR/$1.log)"; }
fb() { echo "{\"uri\":\"$1\",\"kind\":\"$2\",\"batch\":12,\"frames\":33,\"stride\":1,\"buckets\":$B,\"decode\":\"$3\",\"cpu_threads\":$4}"; }
kb() { echo "{\"uri\":\"$K/lance/$1\",\"kind\":\"lance\",\"decode\":\"$2\",\"cpu_threads\":$3}"; }
for rep in 1 2; do
  find $O/h264/ -name '*.mp4' -exec cat {} + >/dev/null
  run W3-opensora-w4 videos.opensora "{\"root\":\"$O/h264\",\"workers\":4}" 20
  run W3-fb-lance-nvdec forebay_videos.forebay "$(fb $O/lance-h264 lance nvdec 0)"
  run W3-fb-lance-cpu10 forebay_videos.forebay "$(fb $O/lance-h264 lance cpu 10)"
  run W3-fb-lance-hybrid8 forebay_videos.forebay "$(fb $O/lance-h264 lance hybrid 8)"
  run W3-fb-folder-hybrid8 forebay_videos.forebay "$(fb $O/h264 folder hybrid 8)"
  for ds in val val320 val320g05; do
    run K-$ds-cpu10 forebay_videos.forebay "$(kb $ds cpu 10)" 60
    run K-$ds-hybrid8 forebay_videos.forebay "$(kb $ds hybrid 8)" 60
  done
done
../pause-downloads.sh cont >/dev/null
echo DONE
