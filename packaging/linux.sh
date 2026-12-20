#!/usr/bin/env bash
# Запускать из окружения разработчика, из корня проекта.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=build/portable/MotionLab
mkdir -p build dist
vendor="scrcpy-linux-x86_64-v5.0.1.tar.gz"
if [[ ! -f "build/$vendor" && -f "vendor/$vendor" ]]; then
    cp "vendor/$vendor" "build/$vendor"
fi
if [[ ! -f "build/$vendor" ]]; then
    curl -fsSL "https://github.com/Genymobile/scrcpy/releases/download/v5.0.1/$vendor" -o "build/$vendor"
fi
echo "9f969d30cc574816077edecda65719c1c70b0aee1df1ba5fa00779ac07b8fd6e  build/$vendor" | sha256sum -c -
echo '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a  pose.task' | sha256sum -c -
if [[ ${1:-} != --pack-only ]]; then
    python -m PyInstaller --noconfirm --distpath build/portable packaging/MotionLab.spec
fi
mkdir -p "$dest/_internal/tools"
tar xzf "build/$vendor" --strip-components=1 -C "$dest/_internal/tools"
python packaging/notices.py
cp packaging/START-RU.txt "$dest"
# Файлы из ZIP могут иметь права 0600. Памятка и лицензии читаются после dpkg -i.
chmod 644 "$dest/START-RU.txt"
chmod -R a+rX "$dest/notices"
if [[ -d .git || -f .git ]]; then
    git rev-parse HEAD >"$dest/REVISION.txt"
else
    cp REVISION.txt "$dest/"
fi
cat >"$dest/MotionLab-Lab" <<'LAUNCH'
#!/bin/sh
exec "$(dirname "$0")/MotionLab" --lab
LAUNCH
chmod +x "$dest/MotionLab-Lab"
cat >"$dest/add-shortcuts.sh" <<'LAUNCH'
#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$dir"
for name in MotionLab MotionLab-Lab; do
    cat >"$dir/$name.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=$name
Exec="$PWD/$name"
Icon=$PWD/_internal/motionlab/studio/mark.svg
Categories=Education;Science;
Terminal=false
DESKTOP
done
LAUNCH
chmod +x "$dest/add-shortcuts.sh"
tar -C build/portable -cf - MotionLab | gzip -1 >dist/MotionLab-Linux-x64.tar.gz
tmp=$(mktemp -d "$PWD/build/deb.XXXXXX")
trap 'python -c "import shutil,sys;shutil.rmtree(sys.argv[1])" "$tmp"' EXIT
mkdir -p "$tmp"/{DEBIAN,opt,usr/share/applications}
chmod 755 "$tmp"
cp -al "$dest" "$tmp/opt/MotionLab"
cat >"$tmp/DEBIAN/control" <<'DEB'
Package: motionlab
Version: 1.1.0-1
Architecture: amd64
Maintainer: MotionLab Team <motionlab@localhost>
Section: education
Priority: optional
Depends: libc6 (>= 2.39), libgl1, libegl1, libgles2, libglib2.0-0t64, libxkbcommon-x11-0, libxcb-cursor0, libxcb-icccm4, libxcb-keysyms1, libxcb-render-util0, libxcb-image0, libxcb-xkb1, libxcb-xinerama0, libxcb-randr0, libxcb-shape0, libxcb-xfixes0, libx11-xcb1, libdbus-1-3, libfontconfig1, libsm6, libxext6, libxi6, libxrender1, libxrandr2, libxinerama1, libxcursor1, libxkbcommon0, libxfixes3, libxcomposite1, libxdamage1, libxtst6, libopengl0, v4l-utils
Description: MotionLab offline sport video analysis and engineering laboratory
DEB
for name in MotionLab MotionLab-Lab; do
    cat >"$tmp/usr/share/applications/$name.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=$name
Exec=/opt/MotionLab/$name
Icon=/opt/MotionLab/_internal/motionlab/studio/mark.svg
Categories=Education;Science;
Terminal=false
DESKTOP
done
dpkg-deb --root-owner-group -Zgzip -z1 --build "$tmp" dist/MotionLab-Ubuntu24-amd64.deb
(cd dist; sha256sum MotionLab-Linux-x64.tar.gz MotionLab-Ubuntu24-amd64.deb >SPORT-SHA256SUMS)
