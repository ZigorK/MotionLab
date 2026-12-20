"""Скопировать доступные лицензии wheel в portable без путей профиля пользователя."""

from pathlib import Path
from importlib.metadata import distribution
import shutil
import sys
import re
import sysconfig

root = Path(__file__).resolve().parents[1]
out = root / "build/portable/MotionLab/notices"
out.mkdir(exist_ok=True, parents=True)
manifest = []
for line in (root / "requirements.txt").read_text().splitlines():
    name = line.split("==")[0]
    dist = distribution(name)
    manifest.append(
        f"{name} {dist.version}  {dist.metadata.get('License-Expression', '')}"
    )
    for f in dist.files or []:
        if not re.search(
            "license|notice|copyright|copying|authors", f.name, re.I
        ) or f.suffix not in ("", ".rst", ".txt", ".md"):
            continue
        p = Path(dist.locate_file(f))
        if p.is_file():
            d = out / name
            d.mkdir(exist_ok=True)
            shutil.copyfile(p, d / f"{len(list(d.iterdir())):02d}-{p.name}")
(out / "components.txt").write_text("\n".join(manifest), encoding="utf-8")
for file in [
    "SPORT_GUIDE.md",
    "SPORT_ALGORITHMS.md",
    "SPORT_SOURCES.md",
    "SPORT_VALIDATION.md",
    "BUILD.md",
    "HANDBOOK.html",
    "ELECTRONICS.md",
    "hardware/MotionLab.kicad_sch",
    "motionlab/studio/guide.html",
    "packaging/COMPONENTS.md",
]:
    shutil.copyfile(root / file, out / Path(file).name)
for p in (
    Path(sys.base_prefix) / "LICENSE.txt",
    Path(sysconfig.get_path("stdlib")) / "LICENSE.txt",
    Path("/usr/share/doc/python3.12/copyright"),
):
    if p.is_file():
        shutil.copyfile(p, out / "Python.txt")
        break
for lic in ["LGPL-3", "GPL-3", "GPL-2", "LGPL-2.1", "Apache-2.0"]:
    p = Path("/usr/share/common-licenses") / lic
    if p.is_file():
        shutil.copyfile(p, out / (lic + ".txt"))

shutil.copytree(root / "benchmarks/sport", out / "benchmarks/sport", dirs_exist_ok=True)
