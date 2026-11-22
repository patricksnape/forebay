#!/usr/bin/env bash
# ImageNet subset image-loader comparison through Python, all loaders, with benchmark hygiene:
# downloads + rustfs paused, files warmed (L0) or evicted (L1) right before each run.
set -u
cd ~/git/forebay/bench/loadbench
P=~/.cache/claude-scratch/lb-main/bin/python; E=~/.cache/claude-scratch/mamba/ffcv/bin/python
V=~/.cache/claude-scratch/datasets/in500/val; T=~/.cache/claude-scratch/datasets/in500/train
OUT=~/.cache/claude-scratch/loadbench/imagenet-python.jsonl
../pause-downloads.sh stop >/dev/null; newgrp docker <<<'docker pause s3' >/dev/null 2>&1
warm() { find "$@" -type f -exec cat {} + > /dev/null; }
wds() { echo "$1/wds/shard-{00000..$(printf %05d $(($(ls $1/wds | wc -l)-1)))}.tar"; }
run() { # tag python loader cfg batches step_ms [evict...]
  local tag=$1 py=$2 l=$3 c=$4 n=$5 st=$6; shift 6
  local ev=(); [ $# -gt 0 ] && ev=(--evict "$@")
  LOADBENCH_OUT=$OUT timeout 1800 $py -m loadbench.run $l --cfg "$c" --batches $n --warmup 20 --step-ms $st --tag $tag "${ev[@]}" >/dev/null 2>&1 || echo "FAIL $tag $l"
}
for mode in L0 L0-pace L1; do
  case $mode in L0) D=$V; n=150; st=0;; L0-pace) D=$V; n=100; st=128;; L1) D=$T; n=280; st=0;; esac
  for l in forebay torch_folder mds wds ffcv; do
    case $l in
      forebay) py=$P; ld=forebay_images.forebay; c="{\"uri\":\"$D/lance\",\"threads\":10}"; f=$D/lance;;
      torch_folder) py=$P; ld=images.torch_folder; c="{\"root\":\"$D/folder\",\"workers\":10}"; f=$D/folder;;
      mds) py=$P; ld=images.mds; c="{\"local\":\"$D/mds\",\"workers\":10}"; f=$D/mds;;
      wds) py=$P; ld=images.wds; c="{\"pattern\":\"$(wds $D)\",\"workers\":10}"; f=$D/wds;;
      ffcv) py=$E; ld=ffcv_images.ffcv; im=true; [ $mode = L1 ] && im=false; c="{\"beton\":\"$D/rn50.beton\",\"workers\":10,\"in_memory\":$im}"; f=$D/rn50.beton;;
    esac
    if [ $mode = L1 ]; then run $mode $py $ld "$c" $n $st $f; else warm $f; run $mode $py $ld "$c" $n $st; fi
  done
done
../pause-downloads.sh cont >/dev/null; newgrp docker <<<'docker unpause s3' >/dev/null 2>&1
echo DONE
