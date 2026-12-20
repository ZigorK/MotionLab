#!/usr/bin/env bash
# Установка в локальную .venv без sudo, одинаковая для обоих ZIP.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -sm) != "Linux x86_64" ]] || ! command -v python3.12 >/dev/null; then
    echo "Проверенная среда — Ubuntu 24.04 x86_64 и Python 3.12. Откройте START.html." >&2
    exit 1
fi
if [[ -f SHA256SUMS ]]; then
    sha256sum --quiet -c SHA256SUMS
fi
if [[ ! -x .venv/bin/python ]]; then
    python3.12 -m venv .venv
fi
.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3,12) and sys.prefix != sys.base_prefix, "Проверьте .venv"'
opts=(--disable-pip-version-check --only-binary=:all:)
if [[ -d wheels ]]; then
    opts+=(--no-index --find-links=wheels)
fi
.venv/bin/python -m pip install "${opts[@]}" -r requirements.txt
.venv/bin/python -m pip check
if [[ -f vendor/scrcpy-linux-x86_64-v5.0.1.tar.gz ]]; then
    mkdir -p .venv/tools
    tar -xzf vendor/scrcpy-linux-x86_64-v5.0.1.tar.gz -C .venv/tools
fi
if [[ -f pose.task ]]; then
    echo '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a  pose.task' | sha256sum -c -
fi
echo 'Установка завершена. Проверка — bash run.sh test. Запуск — bash run.sh'
