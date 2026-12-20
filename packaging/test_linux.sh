set -eu
image=motionlab-test-ubuntu24:local
docker run --init --rm --network none --mount "type=bind,source=$PWD/build/portable/MotionLab,target=/opt/MotionLab,readonly" "$image" bash -c 'set -e; if command -v python3;then exit 2;fi; export LANG=C.UTF-8; cd /tmp; xvfb-run -a /opt/MotionLab/MotionLab --check'
