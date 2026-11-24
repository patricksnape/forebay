#!/usr/bin/env bash
# W3 OpenVid and W7 300VW from S3 (rustfs + 20 ms netem; Lance sets uploaded with bench/sync/s3_put_dir.py,
# manifests rebased onto the prefix) vs the same forebay configs locally. Best configs per workload:
# W3 33-frame 256 px aspect buckets, hybrid 8; W7 32-frame face clips: whole H.264 hybrid 8, pre-cropped
# H.264 hybrid 8, JPEG frame clips (region decode).
set -u
cd ~/git/forebay/bench/loadbench
export AWS_ACCESS_KEY_ID=spike AWS_SECRET_ACCESS_KEY=spikespike AWS_DEFAULT_REGION=us-east-1 AWS_ALLOW_HTTP=true
P=~/.cache/claude-scratch/lb-main/bin/python
DS=~/.cache/claude-scratch/datasets; O=$DS/openvid; W=$DS/body/w7; E=http://localhost:9000
OUT=${OUT:-~/.cache/claude-scratch/loadbench/s3-w3-w7.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
../pause-downloads.sh stop >/dev/null
warm() { $P -m loadbench.cache warm "$@" --evict $DS || echo "WARN not resident: $*"; }
run() { LOADBENCH_OUT=$OUT timeout 1800 $P -m loadbench.run $2 --cfg "$3" --batches ${4:-60} --warmup 5 --tag $1 >>"$LOGDIR/$1.log" 2>&1 || echo "FAIL $1 (log: $LOGDIR/$1.log)"; }
B='[[256,256],[192,336],[336,192]]'
w3() { echo "{\"uri\":\"$1\",\"kind\":\"lance\",\"batch\":12,\"frames\":33,\"stride\":1,\"buckets\":$B,\"decode\":\"hybrid\",\"cpu_threads\":8$2}"; }
T='"batch":4,"frames":32'
for rep in 1 2; do
  warm $O/lance-h264
  run L-W3-hybrid8 forebay_videos.forebay "$(w3 $O/lance-h264 '')" 40
  run S-W3-hybrid8 forebay_videos.forebay "$(w3 s3://bench/openvid/lance-h264 ",\"endpoint\":\"$E\"")" 40
  warm $W/lance
  run L-W7-hybrid8 tracking.forebay "{\"uri\":\"$W/lance\",\"meta\":\"$W\",\"decode\":\"hybrid\",\"cpu_threads\":8,$T}"
  run S-W7-hybrid8 tracking.forebay "{\"uri\":\"s3://bench/w7/lance\",\"meta\":\"$W\",\"decode\":\"hybrid\",\"cpu_threads\":8,\"endpoint\":\"$E\",$T}"
  warm $W/lance-precrop
  run L-W7-precrop-hybrid8 tracking.forebay_precrop "{\"uri\":\"$W/lance-precrop\",\"meta\":\"$W\",\"decode\":\"hybrid\",\"cpu_threads\":8,$T}"
  run S-W7-precrop-hybrid8 tracking.forebay_precrop "{\"uri\":\"s3://bench/w7/lance-precrop\",\"meta\":\"$W\",\"decode\":\"hybrid\",\"cpu_threads\":8,\"endpoint\":\"$E\",$T}"
  warm $W/lance-jpeg
  run L-W7-jpeg-clips10 tracking.forebay_jpeg "{\"uri\":\"$W/lance-jpeg\",\"meta\":\"$W\",\"threads\":10,$T}"
  run S-W7-jpeg-clips10 tracking.forebay_jpeg "{\"uri\":\"s3://bench/w7/lance-jpeg\",\"meta\":\"$W\",\"threads\":10,\"endpoint\":\"$E\",$T}"
done
../pause-downloads.sh cont >/dev/null
echo DONE
