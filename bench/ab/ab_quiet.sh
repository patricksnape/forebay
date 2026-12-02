#!/bin/bash
# usage: ab_quiet.sh OUTDIR ROUNDS: wait for a quiet machine (1-min load < 1.5 for 2 minutes), then interleave
# old (lb-ab-old) / new (lb-main) runs of ab_bench.py (image, timm, video), logging the load each round.
S=~/.cache/claude-scratch; A=$(cd "$(dirname "$0")" && pwd); O=$1
mkdir -p "$O"; cd /tmp
quiet=0
while [ $quiet -lt 4 ]; do
  l=$(cut -d' ' -f1 /proc/loadavg)
  if awk -v l="$l" 'BEGIN{exit !(l < 1.5)}'; then quiet=$((quiet+1)); else quiet=0; fi
  sleep 30
done
echo "quiet at $(date)" >> "$O/log.txt"
for r in $(seq "$2"); do
  for e in old new; do
    if [ "$e" = old ]; then env=lb-ab-old; else env=lb-main; fi
    echo "round $r $e load $(cut -d' ' -f1 /proc/loadavg)" >> "$O/log.txt"
    $S/$env/bin/python $A/ab_bench.py "$O/${e}_$r.json" >> "$O/log.txt" 2>&1
  done
done
echo DONE >> "$O/log.txt"
