#!/usr/bin/env bash
# Lossless (and near-lossless) storage of MPI-Sintel training frames: size, single-thread CPU decode
# rate, NVDEC decode where supported, exactness vs the PNGs (per-frame md5 of decoded rgb24).
#   bench/flow/lossless.sh [PASS=clean]
set -u
S=${S:-$HOME/.cache/claude-scratch/datasets/flow/sintel}
PASS=${1:-clean}
OUT=$S/codec/$PASS
mkdir -p "$OUT"
JOBS=${JOBS:-6}
scenes=$(ls $S/training/$PASS)
enc() { # variant scene
  local v=$1 sc=$2 in="$S/training/$PASS/$2/frame_%04d.png" o="$OUT/$1/$2.mkv"
  mkdir -p "$OUT/$v"; [ -s "$o" ] && return
  local args
  case $v in
    ffv1)        args=(-c:v ffv1 -level 3 -g 1 -slices 4 -pix_fmt gbrp) ;;
    x264rgb-g8)  args=(-c:v libx264rgb -qp 0 -preset medium -g 8 -pix_fmt rgb24) ;;
    x264rgb-g50) args=(-c:v libx264rgb -qp 0 -preset medium -g 50 -pix_fmt rgb24) ;;
    x265ll-g8)   args=(-c:v libx265 -x265-params lossless=1:keyint=8:log-level=error -preset medium -pix_fmt gbrp) ;;
    x265ll-g50)  args=(-c:v libx265 -x265-params lossless=1:keyint=50:log-level=error -preset medium -pix_fmt gbrp) ;;
    x264-444-crf10-g8) args=(-c:v libx264 -crf 10 -preset medium -g 8 -pix_fmt yuv444p) ;;
    x265-444-crf10-g8) args=(-c:v libx265 -x265-params crf=10:keyint=8:log-level=error -preset medium -pix_fmt yuv444p) ;;
    x264-420-crf18-g8) args=(-c:v libx264 -crf 18 -preset medium -g 8 -pix_fmt yuv420p) ;;
  esac
  ffmpeg -hide_banner -loglevel error -y -framerate 24 -i "$in" "${args[@]}" "$o"
}
export -f enc; export S PASS OUT
VARIANTS="ffv1 x264rgb-g8 x264rgb-g50 x265ll-g8 x265ll-g50 x264-444-crf10-g8 x265-444-crf10-g8 x264-420-crf18-g8"
for v in $VARIANTS; do for sc in $scenes; do echo "$v $sc"; done; done | xargs -P $JOBS -n 2 bash -c 'enc "$0" "$1"'
md5s() { ffmpeg -hide_banner -loglevel error "$@" -f framemd5 -pix_fmt rgb24 - | grep -v '^#' | awk -F, '{print $6}'; }
ref=$OUT/ref.md5
[ -s $ref ] || for sc in $scenes; do md5s -i "$S/training/$PASS/$sc/frame_%04d.png"; done > $ref
frames=$(wc -l < $ref)
png_bytes=$(du -cb $S/training/$PASS/*/*.png | tail -1 | cut -f1)
raw=$((frames * 1024 * 436 * 3))
t0=$(date +%s.%N); for sc in $scenes; do ffmpeg -hide_banner -loglevel error -threads 1 -i "$S/training/$PASS/$sc/frame_%04d.png" -f null -; done; t1=$(date +%s.%N)
printf "| %s | %s | %.2f | %.1fx | %.0f | - | exact |\n" png "$PASS" $(echo "$png_bytes/1e9" | bc -l) $(echo "$raw/$png_bytes" | bc -l) $(echo "$frames/($t1-$t0)" | bc -l)
for v in $VARIANTS; do
  b=$(du -cb $OUT/$v/*.mkv | tail -1 | cut -f1)
  t0=$(date +%s.%N); for sc in $scenes; do ffmpeg -hide_banner -loglevel error -threads 1 -i $OUT/$v/$sc.mkv -f null -; done; t1=$(date +%s.%N)
  cpu=$(echo "$frames/($t1-$t0)" | bc -l)
  nv=-
  case $v in x265*) c=hevc_cuvid;; x264*) c=h264_cuvid;; *) c=;; esac
  if [ -n "$c" ]; then
    t0=$(date +%s.%N); ok=1
    for sc in $scenes; do ffmpeg -hide_banner -loglevel error -c:v $c -i $OUT/$v/$sc.mkv -f null - 2>/dev/null || ok=0; done
    t1=$(date +%s.%N); [ $ok = 1 ] && nv=$(printf "%.0f" $(echo "$frames/($t1-$t0)" | bc -l)) || nv=unsupported
  fi
  for sc in $scenes; do md5s -i $OUT/$v/$sc.mkv; done > $OUT/$v.md5
  same=$(paste -d' ' $ref $OUT/$v.md5 | awk '$1==$2' | wc -l)
  ex=$([ "$same" = "$frames" ] && echo exact || echo "lossy ($same/$frames frames equal)")
  printf "| %s | %s | %.2f | %.1fx | %.0f | %s | %s |\n" $v "$PASS" $(echo "$b/1e9" | bc -l) $(echo "$raw/$b" | bc -l) $cpu "$nv" "$ex"
done
echo "frames $frames, raw rgb24 $(echo "$raw/1e9" | bc -l | cut -c1-5) GB"
