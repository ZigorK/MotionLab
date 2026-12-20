"""Декодирование одной видеодорожки. Не читаем звук, не открываем URL."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import av
import numpy as np

from ..camera import Frame


@dataclass(frozen=True)
class Clip:
    path: str
    width: int
    height: int
    codec: str
    fps: float
    duration: float
    rotation: int
    origin: float
    frames: int
    variable: bool


@contextmanager
def opened(path):
    if not Path(path).is_file():
        raise ValueError("Видео не найдено. Выберите локальный файл.")
    try:
        with av.open(
            str(path), options={"protocol_whitelist": "file", "err_detect": "explode"}
        ) as c:
            if not c.streams.video or not set(c.format.name.split(",")) & {
                "mp4",
                "mov",
                "avi",
                "matroska",
                "webm",
                "mpeg",
                "mpegts",
                "mpegvideo",
            }:
                raise ValueError(
                    "Нет поддерживаемой видеодорожки. Экспортируйте видео в MP4 H.264."
                )
            st = c.streams.video[0]
            if st.cctx.width * st.cctx.height > 34000000:
                raise ValueError("Слишком большой кадр. Уменьшите разрешение до 4K.")
            yield c, st
    except av.FFmpegError as e:
        raise ValueError(
            "Ошибка декодирования. Проверьте целостность файла или экспортируйте MP4 H.264."
        ) from e


def seconds(f):
    if f.pts is None or f.is_corrupt:
        raise ValueError(
            "Повреждён кадр или отсутствует время. Пересохраните исходное видео."
        )
    return float(f.pts * f.time_base)


def inspect(path):
    with opened(path) as (c, s):
        pts = []
        for i, f in enumerate(c.decode(s)):
            if not i:
                angle = f.rotation
                w, h = f.width, f.height
                if angle % 90:
                    raise ValueError(
                        "Нестандартный угол поворота. Поверните видео перед загрузкой."
                    )
                if angle % 180:
                    w, h = h, w
            pts.append(seconds(f))
            if i >= 39:
                break
        if len(pts) < 2 or min(np.diff(pts)) <= 0:
            raise ValueError("Не хватает кадров с последовательными метками времени.")
        d = np.diff(pts)
        fps = 1 / np.mean(d)
        duration = (
            float(s.duration * s.time_base)
            if s.duration
            else (c.duration or 0) / av.time_base
        )
        if duration <= 0 and s.frames:
            duration = s.frames / fps
        if duration <= 0:
            raise ValueError("Не определена длительность. Пересохраните видео в MP4.")
        return Clip(
            str(Path(path).resolve()),
            w,
            h,
            s.cctx.name,
            float(fps),
            duration,
            angle,
            pts[0],
            s.frames,
            bool(np.ptp(d) > max(0.0011, 0.05 * np.median(d))),
        )


def frames(clip, start=0, end=None, mirror=False):
    """Интервал [start,end). Строго в порядке показа, без ограничения по частоте."""
    if start < 0 or (end is not None and end <= start):
        raise ValueError("Конец отрезка должен быть позже начала.")
    with opened(clip.path) as (c, s):
        if start > 0:
            try:
                c.seek(
                    int((clip.origin + start) / s.time_base), stream=s, backward=True
                )
            except av.FFmpegError:
                pass
        last = None
        n = 0
        for f in c.decode(s):
            t = seconds(f) - clip.origin
            if t < start - 1e-6:
                continue
            if end is not None and t >= end:
                break
            if last is not None and t <= last:
                raise ValueError("Время кадров нарушено. Пересохраните видео.")
            im = np.rot90(f.to_ndarray(format="bgr24"), clip.rotation // 90)
            if im.shape[:2] != (clip.height, clip.width):
                raise ValueError("Внутри ролика изменилось разрешение.")
            yield Frame(
                np.ascontiguousarray(im[:, ::-1] if mirror else im),
                t,
                n,
                {"source": clip.path},
                monotonic(),
            )
            last = t
            n += 1
        if last is None:
            raise ValueError("Нет кадров на выбранном участке. Проверьте границы.")
        target = min(end or clip.duration, clip.duration)
        if target - last > max(0.7, 4 / clip.fps) and not clip.variable:
            raise ValueError(
                "Видеоряд закончился раньше заявленной длительности. Проверьте повреждения или сократите отрезок."
            )


def snapshot(clip, t=0, mirror=False):
    pos = min(max(0, t), max(0, clip.duration - 1.5 / clip.fps))
    for start in [pos, max(0, pos - 1)]:
        try:
            stream = frames(clip, start, mirror=mirror)
            try:
                return next(stream)
            finally:
                stream.close()
        except ValueError:
            if not start:
                raise
    raise ValueError("Не удалось прочитать кадр")
