#!/usr/bin/env bash
# W5 audio: LibriSpeech train-clean-100 (28,539 FLAC utterances, 100.6 h) to GPU waveform batches of 32.
# NeMo AudioToCharDataset and a plain soundfile DataLoader (10 workers), each unbucketed and with
# semi-sorted duration bucketing; forebay's audio lane unbucketed and with duration buckets. Cache
# hygiene: the baselines read the FLAC folder, forebay the Lance copy; each warmed before its runs.
set -u
cd ~/git/forebay/bench/loadbench
S=~/.cache/claude-scratch; P=$S/lb-main/bin/python; N=$S/nemo-venv/bin/python
DS=$S/datasets; L=$DS/librispeech
OUT=${OUT:-$S/loadbench/w5.jsonl}
LOGDIR=${LOGDIR:-${OUT%.jsonl}.logs}; mkdir -p "$LOGDIR"
../pause-downloads.sh stop >/dev/null
warm() { $P -m loadbench.cache warm "$@" --evict $DS || echo "WARN not resident: $*"; }
run() { LOADBENCH_OUT=$OUT timeout 1800 $1 -m loadbench.run $3 --cfg "$4" --batches ${5:-300} --warmup 10 --tag $2 >>"$LOGDIR/$2.log" 2>&1 || echo "FAIL $2 (log: $LOGDIR/$2.log)"; }
B='"buckets":[4,8,11,13,14,15,16,18]'
for rep in 1 2; do
  warm $L/LibriSpeech/train-clean-100
  run $N W5-nemo audio.nemo '{}'
  run $N W5-nemo-bucket audio.nemo '{"bucket":true}'
  run $P W5-torch audio.torch_soundfile '{}'
  run $P W5-torch-bucket audio.torch_soundfile '{"bucket":true}'
  warm $L/lance-train-clean-100
  run $P W5-fb audio.forebay '{}'
  run $P W5-fb-bucket audio.forebay "{$B}"
done
../pause-downloads.sh cont >/dev/null
echo DONE
