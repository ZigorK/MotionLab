#!/usr/bin/env bash
# Paul Sandburg Fitness • CC BY 3.0 • см. SPORT_SOURCES.md
set -eu
cd "$(dirname "$0")/.."
mkdir -p runs/sport
input="runs/sport/jacks.webm"
if [ ! -f "$input" ]; then
    curl -fsSL "https://upload.wikimedia.org/wikipedia/commons/f/f1/Jumping_Jacks-GcfADxQr0kI.webm" -o "$input"
fi
echo 'b0f95f3e281ed3f6ecd5294cc1d3dd5ed55d9606cda7a69d55195ee7187cb11b  runs/sport/jacks.webm' | sha256sum -c -
ffmpeg -v error -y -i "$input" -ss 5 -t 6 -an -map_metadata -1 -vf scale=1280:720 -c:v libvpx-vp9 -b:v 0 -crf 28 -threads 4 -row-mt 1 -speed 4 sample.webm
