"""Make the sport-1.0 handover from the verified release, without traversing user folders.

Prepare the wheels under build/transfer-check/builder with pip download --only-binary=:all:
--no-deps for the four versions in BUILDER. Run python scripts/transfer.py on Ubuntu.
"""

import base64
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
OUT = DIST / "MotionLab-Transfer"
RELEASE = ROOT / "benchmarks/sport/release.json"
BUILDER = {
    "altgraph-0.17.5-py2.py3-none-any.whl": "f3a22400bce1b0c701683820ac4f3b159cd301acab067c51c653e06961600597",
    "pyinstaller-6.22.3-py3-none-manylinux2014_x86_64.whl": "451a4ae14b719365bf1a2f0a99dae7b3463060061c3a394c70d5264cfb439528",
    "pyinstaller_hooks_contrib-2026.11-py3-none-any.whl": "20709535dc4e30d19b1767097ce622f40e12c3112b88d084a1289d01f1183f1b",
    "setuptools-84.2.1-py3-none-any.whl": "ca140b45d5325a9478f880e351484f62fef15f336462e449ca0c03c873d589c2",
}
READY = ["MotionLab-Ubuntu24-amd64.deb", "MotionLab-Linux-x64.tar.gz"]
SOURCE = "MotionLab-Ubuntu24.zip"
GUIDE = "MotionLab.html"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_guide():
    doc = (ROOT / "scripts/transfer.html").read_text(encoding="utf-8")
    for marker, file in [
        ("HOME", DIST / "MotionLab-Home.png"),
        ("RESULT", DIST / "MotionLab-Results.png"),
        ("LAB", ROOT / "guide/arm.png"),
        ("ICON", ROOT / "motionlab/studio/mark.svg"),
    ]:
        kind = "svg+xml" if file.suffix == ".svg" else "png"
        uri = (
            "data:image/"
            + kind
            + ";base64,"
            + base64.b64encode(file.read_bytes()).decode()
        )
        doc = doc.replace("@@" + marker + "@@", uri)
    return doc


def main():
    release = json.loads(RELEASE.read_text())
    for name in [SOURCE, *READY, "MotionLab-Home.png", "MotionLab-Results.png"]:
        if digest(DIST / name) != release["files"][name]["sha256"]:
            raise ValueError(f"Контрольная сумма выпуска не совпала для {name}")
    OUT.mkdir(exist_ok=True)
    guide = make_guide()
    target = OUT / "MotionLab-Full.zip"
    tmp = target.with_suffix(".tmp")
    with ZipFile(DIST / SOURCE) as src, ZipFile(tmp, "w") as dst:
        manifest = {}

        def add(name, body):
            if name in manifest or ".." in Path(name).parts or name.startswith("/"):
                raise ValueError(f"Недопустимый путь {name}")
            manifest[name] = hashlib.sha256(body).hexdigest()
            mode = (
                ZIP_STORED
                if name.endswith((".whl", ".gz", ".webm", ".task"))
                else ZIP_DEFLATED
            )
            dst.writestr("MotionLab/project/" + name, body, compress_type=mode)

        if src.read("MotionLab/REVISION.txt").decode().strip() != release["revision"]:
            raise ValueError("Исходники и установщик разных выпусков")
        for entry in src.namelist():
            name = entry.removeprefix("MotionLab/")
            if name not in ("SHA256SUMS", "PROJECT_STATUS.md"):
                add(name, src.read(entry))
        for name in [
            "PROJECT_STATUS.md",
            "benchmarks/sport/release.json",
            "scripts/transfer.py",
            "scripts/transfer.html",
        ]:
            add(name, (ROOT / name).read_bytes())
        for wheel, sha in BUILDER.items():
            path = ROOT / "build/transfer-check/builder" / wheel
            if digest(path) != sha:
                raise ValueError(f"Проверьте пакет {wheel}")
            add("wheels/" + wheel, path.read_bytes())
        lines = "".join(f"{h}  {name}\n" for name, h in sorted(manifest.items()))
        dst.writestr("MotionLab/project/SHA256SUMS", lines)
        for name in READY:
            dst.write(DIST / name, "MotionLab/Ubuntu/" + name)
        dst.writestr(
            "MotionLab/Ubuntu/SHA256SUMS",
            "".join(
                release["files"][name]["sha256"] + "  " + name + "\n" for name in READY
            ),
        )
        dst.writestr(
            "MotionLab/" + GUIDE,
            guide.replace("<!--DIGEST-->", ""),
            compress_type=ZIP_DEFLATED,
        )
    with ZipFile(tmp) as z:
        if broken := z.testzip():
            raise ValueError(f"Ошибка чтения {broken}")
    checksum = digest(tmp)
    doc = guide.replace(
        "<!--DIGEST-->",
        f'<p>SHA-256 файла MotionLab-Full.zip</p><code class="hash">{checksum}</code>',
    )
    if re.search(r"@@[A-Z]+@@", doc):
        raise ValueError("Не все ресурсы встроены")
    tmp.replace(target)
    (OUT / GUIDE).write_text(doc, encoding="utf-8")
    print(target, target.stat().st_size, checksum)


if __name__ == "__main__":
    main()
