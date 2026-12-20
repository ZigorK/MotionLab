"""Выбираются только явные устройства. Никакого открытия Camera(0) по умолчанию."""

import re
import subprocess
import sys
from dataclasses import dataclass
from time import monotonic

from .. import camera
from ..android import ScrcpySource


@dataclass(frozen=True)
class Mode:
    size: tuple
    fps: int
    high: bool = False
    fmt: str = ""

    def label(self):
        return (
            f"{self.size[0]} × {self.size[1]}   ·   {self.fps} кадр/с "
            + (" · High speed" if self.high else "")
            + (" · " + self.fmt if self.fmt else "")
        )


def ordered(modes, target=60):
    return sorted(
        set(modes),
        key=lambda m: (
            min(m.size) < 720,
            abs(m.fps - target),
            abs(max(m.size) - 1920),
            m.fmt != "MJPG",
            m.high,
        ),
    )


def uvc_modes(text):
    modes = []
    size = None
    fmt = ""
    for line in text.splitlines():
        if m := re.search(r"\[\d+\]: '(.{4})'", line):
            fmt = m[1]
            size = None
        if m := re.search(r"Size: Discrete (\d+)x(\d+)", line):
            size = tuple(map(int, m.groups()))
        if size and (m := re.search(r"\(([\d.]+) fps\)", line)):
            modes.append(Mode(size, round(float(m[1])), False, fmt))
    return ordered(modes)


def android_modes(text):
    cameras = {}
    for part in text.split("--camera-id=")[1:]:
        head, *lines = part.splitlines()
        key = head.split()[0]
        if "(back," not in head or not key.isdecimal():
            continue

        def rates(line):
            m = re.search(r"fps=\{([^}]+)\}", line)
            return list(map(int, re.findall(r"\d+", m[1]))) if m else []

        high = False
        modes = []
        for line in lines:
            if "camera-high-speed" in line:
                high = True
            if m := re.search(r"- (\d+)x(\d+)", line):
                for hz in rates(line if high else head):
                    if 1 <= hz <= 480:
                        modes.append(Mode(tuple(map(int, m.groups())), hz, high))
        if modes:
            cameras[key] = ordered(modes)
    return cameras


def android_list():
    try:
        out = subprocess.run(
            ["scrcpy", "-d", "--list-camera-sizes"],
            capture_output=True,
            timeout=15,
            text=True,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ValueError(
            "Нет ответа scrcpy. Проверьте установку и разрешение отладки USB на телефоне."
        ) from e
    modes = android_modes(out.stdout + "\n" + out.stderr)
    if not modes:
        raise ValueError(
            "Камера Android не найдена. Подключите один телефон Android 12+, разрешите USB-отладку и подтвердите доступ."
        )
    return [
        ("android:" + i, "Android USB · задняя камера " + i, v)
        for i, v in modes.items()
    ]


def sources():
    if sys.platform == "win32":
        from PySide6.QtMultimedia import QMediaDevices

        result = []
        for cam in QMediaDevices.videoInputs():
            name = cam.description()
            modes = ordered(
                [
                    Mode(
                        (f.resolution().width(), f.resolution().height()),
                        round(f.maxFrameRate()),
                    )
                    for f in cam.videoFormats()
                    if f.maxFrameRate() > 0
                ]
            )
            if modes:
                result.append(("dshow:" + name, name, modes))
        return result
    import shutil

    if not shutil.which("v4l2-ctl"):
        raise ValueError(
            "Для списка USB-режимов нужен пакет v4l-utils. Установите его через менеджер программ Ubuntu."
        )
    result = []
    for dev, name in camera.devices().items():
        modes = uvc_modes(camera.formats(dev))
        if modes:
            result.append((dev, f"{name} · {dev}", modes))
    return result


class DirectShow:
    def __init__(self, name, mode):
        import av

        self.ctx = av.open(
            "video=" + name,
            format="dshow",
            options={"video_size": "%dx%d" % mode.size, "framerate": str(mode.fps)},
        )
        self.stream = enumerate(self.ctx.decode(video=0))
        self.fps = mode.fps

    def read(self):
        i, f = next(self.stream)
        t = monotonic()
        return camera.Frame(f.to_ndarray(format="bgr24"), t, i, {}, t)

    def close(self):
        self.ctx.close()


def connect(device, mode):
    if device.startswith("android:"):
        return ScrcpySource(
            mode.size, mode.fps, high_speed=mode.high, camera_id=device.split(":")[1]
        )
    if device.startswith("dshow:"):
        return DirectShow(device[6:], mode)
    return camera.AndroidUsbCameraSource(
        device, size=mode.size, fps=mode.fps, fourcc=mode.fmt
    )
