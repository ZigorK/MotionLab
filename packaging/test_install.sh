#!/usr/bin/env bash
# Только внутри одноразового контейнера. Нет доступа к сети, видео и звуку.
set -euo pipefail
docker run --init --rm --network none --user root \
    --mount "type=bind,source=$PWD/dist/MotionLab-Ubuntu24-amd64.deb,target=/tmp/app.deb,readonly" \
    --mount "type=bind,source=$PWD/dist/MotionLab-Linux-x64.tar.gz,target=/tmp/app.tar.gz,readonly" \
    motionlab-test-ubuntu24:local bash -ec '
    if command -v python3;then exit 2;fi
    cd /home/ubuntu
    dpkg -i /tmp/app.deb
    test -x /opt/MotionLab/MotionLab-Lab
    test -f /usr/share/applications/MotionLab.desktop
    su ubuntu -c "test -r /opt/MotionLab/START-RU.txt && test -r /opt/MotionLab/notices/SPORT_SOURCES.md && test -r /opt/MotionLab/notices/benchmarks/sport/speed.json"
    su ubuntu -c "LANG=C.UTF-8 xvfb-run -a /opt/MotionLab/MotionLab --check"
    dpkg -r motionlab
    su ubuntu -c "tar xf /tmp/app.tar.gz && test -r ./MotionLab/START-RU.txt && LANG=C.UTF-8 xvfb-run -a ./MotionLab/MotionLab --check"
    '
