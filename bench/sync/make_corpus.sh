#!/usr/bin/env bash
# A/V sync conformance corpus: a white flash frame and a 10 ms 1 kHz beep at every whole second
# (from 1 s), in presentation time, across containers/codecs/timing edge cases.
set -euo pipefail
out=${1:?usage: make_corpus.sh OUT_DIR}
mkdir -p "$out"
ff() { ffmpeg -hide_banner -loglevel error -y "$@"; }
D=6                       # seconds
FLASH="drawbox=c=white:t=fill:enable='gte(t,0.5)*lt(mod(t+0.0001,1),0.02)'"
beep() { echo "aevalsrc='if(gte(t,0.5)*lt(mod(t+$1,1),0.01),0.8*sin(2*PI*1000*(mod(t+$1,1))),0)':s=48000:d=$D"; }
V="color=black:size=320x180:rate=30:d=$D"
VENC=(-c:v h264_nvenc -g 30 -bf 2)

# 1-2: AAC in MP4 (priming) and MKV
ff -f lavfi -i "$V" -f lavfi -i "$(beep 0)" -vf "$FLASH" "${VENC[@]}" -c:a aac -ac 1 "$out/mp4_aac.mp4"
ff -f lavfi -i "$V" -f lavfi -i "$(beep 0)" -vf "$FLASH" "${VENC[@]}" -c:a aac -ac 1 "$out/mkv_aac.mkv"
# 3: audio track starts 0.3 s late (edit list); content shifted so beeps still land on whole seconds
ff -f lavfi -i "$V" -itsoffset 0.3 -f lavfi -i "$(beep 0.3)" -vf "$FLASH" "${VENC[@]}" -c:a aac -ac 1 "$out/mp4_audio_offset.mp4"
# 4: variable frame rate video (30 fps, then 15 fps after 2 s)
ff -f lavfi -i "$V" -f lavfi -i "$(beep 0)" -vf "$FLASH,select='lt(t\,2)+not(mod(n\,2))'" -fps_mode vfr "${VENC[@]}" -c:a aac -ac 1 "$out/mp4_vfr.mp4"
# 5: whole file shifted to start at 10 s
ff -f lavfi -i "$V" -f lavfi -i "$(beep 0)" -vf "$FLASH" "${VENC[@]}" -c:a aac -ac 1 -output_ts_offset 10 "$out/mkv_ts_offset.mkv"
# 6-8: other audio codecs
ff -f lavfi -i "$V" -f lavfi -i "$(beep 0)" -vf "$FLASH" "${VENC[@]}" -c:a flac "$out/mkv_flac.mkv"
ff -f lavfi -i "$V" -f lavfi -i "$(beep 0)" -vf "$FLASH" "${VENC[@]}" -c:a libmp3lame -ac 1 "$out/mp4_mp3.mp4"
ff -f lavfi -i "$V" -f lavfi -i "$(beep 0)" -vf "$FLASH" "${VENC[@]}" -c:a libopus "$out/mkv_opus.mkv"
ls "$out"
