#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    echo 'Сначала выполните bash scripts/setup.sh' >&2
    exit 1
fi
export PATH="$PWD/.venv/tools/scrcpy-linux-x86_64-v5.0.1:$PWD/.venv/bin:$PATH"
case "${1:-gui}" in
    gui|sport) exec .venv/bin/python -m motionlab ;;
    lab|--lab) exec .venv/bin/python -m motionlab --lab ;;
    test) exec .venv/bin/python -m pytest -q -rs ;;
    demo) exec .venv/bin/python -m motionlab.experiments ;;
    example) exec .venv/bin/python -m motionlab.example ;;
    usb) scrcpy --version; exec adb devices -l ;;
    lift|curl) exec .venv/bin/python -m motionlab.guided --exercise "$1" ;;
    *) echo 'bash run.sh [gui|lab|test|demo|example|usb|lift|curl]' >&2; exit 2 ;;
esac
