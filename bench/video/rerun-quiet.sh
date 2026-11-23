#!/usr/bin/env bash
# Clean reruns (quiet machine, rustfs paused, page-cache hygiene: evict every other dataset, warm the
# target, require >= 98% resident) of W3 OpenVid, K400 decode modes, W6 flow. Two repeats.
set -u
cd ~/git/forebay/bench/loadbench
P=~/.cache/claude-scratch/lb-main/bin/python
DS=~/.cache/claude-scratch/datasets
OUT=${OUT:-~/.cache/claude-scratch/loadbench/rerun-quiet.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
B='[[256,256],[192,336],[336,192]]'
../pause-downloads.sh stop >/dev/null
warm() { $P -m loadbench.cache warm "$@" --evict $DS || echo "WARN not resident: $*"; }
run() { LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches ${4:-40} --warmup 3 --tag $1 >>"$LOGDIR/$1.log" 2>&1 || echo "FAIL $1 (log: $LOGDIR/$1.log)"; }
w3() { echo "{\"uri\":\"$1\",\"kind\":\"$2\",\"batch\":12,\"frames\":33,\"stride\":1,\"buckets\":$B,\"decode\":\"$3\",\"cpu_threads\":$4}"; }
kb() { echo "{\"uri\":\"$DS/k400/lance/$1\",\"kind\":\"lance\",\"decode\":\"$2\",\"cpu_threads\":$3}"; }
for rep in 1 2; do
  warm $DS/openvid/h264
  run W3-opensora-w4 videos.opensora "{\"root\":\"$DS/openvid/h264\",\"workers\":4}" 20
  run W3-fb-folder-hybrid8 forebay_videos.forebay "$(w3 $DS/openvid/h264 folder hybrid 8)"
  warm $DS/openvid/lance-h264
  run W3-fb-lance-nvdec forebay_videos.forebay "$(w3 $DS/openvid/lance-h264 lance nvdec 0)"
  run W3-fb-lance-cpu10 forebay_videos.forebay "$(w3 $DS/openvid/lance-h264 lance cpu 10)"
  run W3-fb-lance-hybrid8 forebay_videos.forebay "$(w3 $DS/openvid/lance-h264 lance hybrid 8)"
  for ds in val val320 val320g05; do
    warm $DS/k400/lance/$ds
    run K-$ds-nvdec forebay_videos.forebay "$(kb $ds nvdec 0)" 60
    run K-$ds-cpu10 forebay_videos.forebay "$(kb $ds cpu 10)" 60
    run K-$ds-hybrid8 forebay_videos.forebay "$(kb $ds hybrid 8)" 60
  done
  warm $DS/k400/val320
  run K-val320-torchcodec-cpu videos.torchcodec_cpu "{\"root\":\"$DS/k400/val320\"}"
  run K-val320-videomae videos.videomae "{\"root\":\"$DS/k400/val320\"}"
  warm $DS/flow/sintel/training
  run W6-raft-w10 flow.raft "{\"root\":\"$DS/flow/sintel\",\"workers\":10}" 100
  warm $DS/flow/sintel/lance-raw
  run W6-fb-raw-batched flow.forebay_raw "{\"uri\":\"$DS/flow/sintel/lance-raw\",\"batched\":true}" 200
  run W6-fb-raw-persample flow.forebay_raw "{\"uri\":\"$DS/flow/sintel/lance-raw\",\"batched\":false}" 200
done
../pause-downloads.sh cont >/dev/null
echo DONE
