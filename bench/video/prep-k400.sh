#!/usr/bin/env bash
# K400 val subset variants for the video ladder (bench/video/ladder.sh):
#   val           the original YouTube-derived mp4s (flat folder)
#   val320        short side 320, x264 defaults (the usual "preprocessed" K400 release; long GOPs)
#   val320g05     short side 320, a keyframe every 0.5 s (what forebay explain recommends)
# and a Lance + forebay manifest dataset of each (lance/<name>).
set -euo pipefail
D=${D:-$HOME/.cache/claude-scratch/datasets/k400}
PY=${PY:-$HOME/.cache/claude-scratch/forebay-venv/bin/python}
MANIFEST_BIN=${MANIFEST_BIN:-$HOME/git/forebay/target/release/forebay-manifest}
JOBS=${JOBS:-6}
enc() {  # in out gop|-
  local vf="scale='if(lt(iw,ih),320,-2)':'if(lt(iw,ih),-2,320)'" kf=()
  [ "$3" != "-" ] && kf=(-force_key_frames "expr:gte(t,n_forced*$3)" -sc_threshold 0)
  ffmpeg -hide_banner -loglevel error -y -i "$1" -map 0:v:0 -map '0:a?' -vf "$vf" -c:v libx264 -preset veryfast \
    -crf 20 -pix_fmt yuv420p "${kf[@]}" -c:a copy -movflags +faststart "$2"
}
export -f enc
for v in val320:- val320g05:0.5; do
  name=${v%%:*} gop=${v##*:}
  mkdir -p "$D/$name"
  ls "$D/val" | grep '\.mp4$' | xargs -P "$JOBS" -I{} bash -c '[ -s "$0/$1/$3" ] || enc "$0/val/$3" "$0/$1/$3" "$2" || echo "fail $3"' "$D" "$name" "$gop" {}
  echo "$name: $(ls "$D/$name" | wc -l) files, $(du -sh "$D/$name" | cut -f1)"
done
mkdir -p "$D/lance"
for name in val val320 val320g05; do
  [ -d "$D/lance/$name/_forebay" ] && continue
  (cd "$HOME" && "$PY" -m forebay.tools.ingest_video "$D/lance/$name" "$D/$name" --workers 8 --manifest-bin "$MANIFEST_BIN")
done
