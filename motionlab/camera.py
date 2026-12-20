"""BGR. Время live — monotonic после read, файл — PTS или номер/fps."""

import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Protocol

import cv2 as cv
import numpy as np


@dataclass
class Frame:
    image: np.ndarray
    time: float
    index: int
    params: dict
    received: float
    state: str = "поток"

    @property
    def size(self):
        return self.image.shape[1::-1]


class Source(Protocol):
    def read(self) -> Frame | None: ...
    def close(self): ...


def devices():
    return {
        str(Path("/dev") / p.name): (p / "name").read_text().strip()
        for p in sorted(Path("/sys/class/video4linux").glob("video*"))
    }


def formats(path):
    try:
        return subprocess.check_output(
            ["v4l2-ctl", "-d", path, "--list-formats-ext"], text=True, timeout=3
        )
    except (OSError, subprocess.SubprocessError):
        return "Список форматов недоступен"


class VideoFileSource:
    live = False

    def __init__(self, path, size=(1280, 720), fps=30, fourcc=""):
        self.cap = cv.VideoCapture(str(path), cv.CAP_V4L2 if self.live else cv.CAP_ANY)
        if not self.cap.isOpened():
            self.close()
            raise OSError(f"Нет доступа к источнику {path}")
        if self.live:
            if fourcc:
                self.cap.set(cv.CAP_PROP_FOURCC,cv.VideoWriter_fourcc(*fourcc))
            for k, v in [
                (cv.CAP_PROP_FRAME_WIDTH, size[0]),
                (cv.CAP_PROP_FRAME_HEIGHT, size[1]),
                (cv.CAP_PROP_FPS, fps),
                (cv.CAP_PROP_BUFFERSIZE, 1),
            ]:
                self.cap.set(k, v)
        self.fps = self.cap.get(cv.CAP_PROP_FPS)
        self.size = tuple(
            int(self.cap.get(k))
            for k in (cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT)
        )
        self.params = dict(
            source=str(path),
            nominal=self.fps,
            size=self.size,
            requested_supported=(size == self.size and abs(fps - self.fps) < 0.5)
            if self.live
            else None,
        )
        self.index = 0
        self.last = None
        self.drops = 0
        self.state = "открыт"
        self.timeline = None
        side = Path(path).with_suffix(".times.csv")
        if not self.live and side.is_file():
            with side.open() as f:
                self.timeline = [float(row["time"]) for row in csv.DictReader(f)]

    def read(self):
        ok, image = self.cap.read()
        now = monotonic()
        if not ok:
            self.close()
            if self.live:
                raise OSError("Видеопоток прерван. Проверьте USB и подключитесь снова")
            return None
        t = now if self.live else self.cap.get(cv.CAP_PROP_POS_MSEC) / 1000
        if self.timeline is not None:
            t = self.timeline[self.index]
        elif not self.live and (
            not np.isfinite(t) or t < 0 or (self.last is not None and t <= self.last)
        ):
            if self.fps <= 0:
                raise ValueError("Нет временной шкалы видео")
            t = self.index / self.fps
        if self.last is not None:
            if t <= self.last:
                raise ValueError("Немонотонное время видео")
            self.drops += max(0, round((t - self.last) * self.fps) - 1)
        self.state = "поток"
        f = Frame(image, t, self.index, self.params, now)
        self.index += 1
        self.last = t
        return f

    def close(self):
        self.cap.release()
        self.state = "закрыт"


class LocalCameraSource(VideoFileSource):
    live = True


class AndroidUsbCameraSource(LocalCameraSource):
    """UVC или выход scrcpy, оба читаются через V4L2."""

    def __init__(self, path, **options):
        if not str(path).startswith("/dev/video"):
            raise ValueError("Укажите устройство V4L2")
        super().__init__(path, **options)


class Recorder:
    def __init__(self, path, fps, size):
        self.file = Path(path).with_suffix(".times.csv").open("x")
        self.csv = csv.writer(self.file)
        self.csv.writerow(["index", "time", "received"])
        self.writer = cv.VideoWriter(
            str(path), cv.VideoWriter_fourcc(*"MJPG"), fps, size
        )
        if not self.writer.isOpened():
            self.close()
            raise OSError("Недоступен кодек MJPG")

    def add(self, frame):
        self.writer.write(frame.image)
        self.csv.writerow([frame.index, frame.time, frame.received])

    def close(self):
        self.writer.release()
        self.file.close()
