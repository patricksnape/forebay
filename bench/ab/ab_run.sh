#!/bin/bash
# usage: ab_run.sh OUTDIR ROUNDS
S=~/.cache/claude-scratch; P=$(cd "$(dirname "$0")" && pwd); O=$1
mkdir -p "$O"; cd /tmp
$S/lb-main/bin/python $P/ab_bench.py "$O/warm.json" > "$O/log.txt" 2>&1
for r in $(seq "$2"); do
  for e in old new; do
    if [ "$e" = old ]; then env=lb-ab-old; else env=lb-main; fi
    $S/$env/bin/python $P/ab_bench.py "$O/${e}_$r.json" >> "$O/log.txt" 2>&1
    $S/$env/bin/python $P/ab_bench2.py "$O/${e}2_$r.json" >> "$O/log.txt" 2>&1
  done
done
