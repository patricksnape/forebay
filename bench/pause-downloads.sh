#!/usr/bin/env bash
# Pause (stop) or resume (cont) background dataset downloads so they don't disturb benchmarks.
sig=${1:-stop}
for p in $(pgrep -f "curl -sSfL" ; pgrep -f "dl-venv/bin/hf"); do kill -$( [ $sig = stop ] && echo STOP || echo CONT ) $p 2>/dev/null && echo "$sig $p"; done
