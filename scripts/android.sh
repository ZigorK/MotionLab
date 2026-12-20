#!/bin/bash
set -eu
sink=${1:?Передайте путь к свободному устройству v4l2loopback}
[[ "$sink" =~ ^/dev/video[0-9]+$ && -c "$sink" ]] || exit 2
v4l2-ctl -d "$sink" -D | grep -qi loopback || { echo "Ожидается v4l2loopback"; exit 1; }
adb -d get-state
help=$(scrcpy --help)
for flag in --video-source --camera-facing --v4l2-sink --no-video-playback --no-audio --camera-size --camera-fps --select-usb; do
  grep -q -- "$flag" <<< "$help" || { echo "Версия scrcpy не поддерживает $flag"; exit 1; }
done
exec scrcpy --select-usb --video-source=camera --camera-facing=back --no-audio --no-video-playback --v4l2-sink="$sink" --camera-size="${2:-1280x720}" --camera-fps="${3:-30}"
