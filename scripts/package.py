"""Два архива из фиксированного коммита, без личных файлов и рабочих каталогов."""

import argparse
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist"
SCRCPY = "scrcpy-linux-x86_64-v5.0.1.tar.gz"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def virtual_example():
    """Опыт без устройств в отдельной директории. Каталог runs пользователя не читается."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.path.insert(0,sys.argv[1]); "
                    "from motionlab.example import generate; generate()"
                ),
                str(ROOT),
            ],
            cwd=tmp,
            check=True,
        )
        (html,) = Path(tmp).glob("runs/*/arm_report.html")
        return html.read_bytes()


def assemble(scrcpy, wheels, example):
    commit = git("rev-parse", "HEAD").decode().strip()
    archive = OUT / ("MotionLab-Ubuntu24.zip" if wheels else "MotionLab-Light.zip")
    sources = git("ls-tree", "-r", "--name-only", commit).decode().splitlines()
    manifest = []
    with zipfile.ZipFile(archive.with_suffix(".tmp"), "w") as z:

        def add(name, data, method=zipfile.ZIP_DEFLATED):
            z.writestr("MotionLab/" + name, data, compress_type=method)
            manifest.append(f"{sha(data)}  {name}\n")

        for name in sources:
            if (
                "/" not in name
                and (
                    name.endswith(".md")
                    or name
                    in {
                        "run.sh",
                        ".gitignore",
                        "requirements.txt",
                        "chessboard.svg",
                        "START.html",
                        "HANDBOOK.html",
                    }
                )
            ) or name.startswith(
                (
                    "tests/",
                    "motionlab/",
                    "guide/",
                    "benchmarks/",
                    "hardware/",
                    "scripts/",
                    "packaging/",
                    ".github/workflows/",
                )
            ):
                if Path(name).suffix in {
                    ".avi",
                    ".mp4",
                    ".webm",
                    ".mkv",
                    ".mov",
                    ".jsonl",
                    ".csv",
                }:
                    raise ValueError(f"Проверьте состав сборки {name}")
                add(name, git("show", f"{commit}:{name}"))
        # No local recording folders are traversed. Only the licensed example.
        add("sample.webm", (ROOT / "sample.webm").read_bytes(), zipfile.ZIP_STORED)
        add("EXAMPLE.html", example)
        add("REVISION.txt", (commit + "\n").encode())
        for path, target, digest in (
            (
                ROOT / "pose.task",
                "pose.task",
                "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
            ),
            (
                scrcpy,
                "vendor/" + SCRCPY,
                "9f969d30cc574816077edecda65719c1c70b0aee1df1ba5fa00779ac07b8fd6e",
            ),
        ):
            data = path.read_bytes()
            if sha(data) != digest:
                raise ValueError(f"Проверьте SHA-256 {path}")
            add(target, data, zipfile.ZIP_STORED)
        for wheel in wheels:
            add("wheels/" + wheel.name, wheel.read_bytes(), zipfile.ZIP_STORED)
        z.writestr("MotionLab/SHA256SUMS", "".join(manifest))
    archive.with_suffix(".tmp").replace(archive)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n")
    print(archive, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scrcpy_tar", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    wheels = sorted((OUT / "wheels").glob("*.whl"))
    if not wheels:
        parser.error("Сначала скачайте пакеты в dist/wheels")
    example = virtual_example()
    (OUT / "MotionLab-Example.html").write_bytes(example)
    assemble(args.scrcpy_tar, [], example)
    assemble(args.scrcpy_tar, wheels, example)
