#!/usr/bin/env bash
# Interleaved A/B: raw object_store ranged GETs vs Lance read_blobs, same bytes/read size, 3 rounds.
P="$HOME/.cache/claude-scratch/lance-venv/bin/python -I lance/lance_gate.py read --name clips4m --batch 64"
for r in 1 2 3; do
  echo "round $r load=$(cut -d' ' -f1 /proc/loadavg)"
  s3bench/target/release/s3bench get --count 2 --read-kb 4096 --conc 64 --total-mb 2048 | tail -1 | awk '{print "  raw   4MiB x64 over 2 objs:", $3, "GB/s"}'
  LANCE_IO_THREADS=64 LANCE_MAX_IOP_SIZE=16777216 $P --order random 2>&1 | grep read | sed 's/^/  /'
  LANCE_IO_THREADS=64 LANCE_MAX_IOP_SIZE=16777216 $P --order sequential 2>&1 | grep read | sed 's/^/  /'
done
