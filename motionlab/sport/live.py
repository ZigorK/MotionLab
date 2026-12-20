"""Живой источник → очереди записи и последней позы. Запись только после start()."""

import shutil
import threading
from collections import deque
from fractions import Fraction
from pathlib import Path
from queue import Empty, Full, Queue
from time import monotonic

import av
import numpy as np

from .advice import annotated, reliable
from .compare import evaluate
from .catalog import CALISTHENICS
from .motion import segments
from .pipeline import Reader
from .quality import frequency


class Writer:
    def __init__(self, path, frame, fps):
        self.ctx = av.open(str(path), "w", format="matroska")
        self.s = self.ctx.add_stream("mjpeg", rate=max(1, round(fps)))
        codec = self.s.cctx
        codec.width, codec.height = frame.size
        codec.pix_fmt = "yuvj420p"
        codec.time_base = Fraction(1, 1000)
        self.t0 = frame.time
        self.last = -1

    def write(self, frame):
        v = av.VideoFrame.from_ndarray(frame.image, format="bgr24")
        v.pts = round((frame.time - self.t0) * 1000)
        if v.pts <= self.last:
            raise ValueError("Нарушена последовательность кадров камеры")
        self.last = v.pts
        v.time_base = Fraction(1, 1000)
        self.ctx.mux(self.s.encode(v))

    def close(self):
        try:
            self.ctx.mux(self.s.encode())
        finally:
            self.ctx.close()


def rate(stamps):
    return (
        (len(stamps) - 1) / (stamps[-1] - stamps[0])
        if len(stamps) > 1 and stamps[-1] > stamps[0]
        else 0.0
    )


class Live:
    def __init__(
        self, factory, path, fps, ex, people, reference, swap=False, mirror=False
    ):
        self.factory, self.path, self.fps = factory, Path(path), fps
        self.ex, self.people, self.ref, self.swap, self.mirror = (
            ex,
            people,
            reference,
            swap,
            mirror,
        )
        self.recording = threading.Event()
        self.stop = threading.Event()
        self.latest = Queue(1)
        self.archive = Queue(16)
        self.output = deque(maxlen=1)
        self.error = None
        self.ready = False
        self.stats = dict(
            requested=fps,
            received=0,
            written=0,
            missed_recording=0,
            missed_inference=0,
            estimated_gaps=0,
        )
        self.sensor, self.decoded, self.pose, self.ui = [
            deque(maxlen=90) for _ in range(4)
        ]

    def start(self):
        if not self.ready or self.stop.is_set():
            raise ValueError("Дождитесь устойчивой позы и частоты.")
        if shutil.disk_usage(self.path.parent).free < 300_000_000:
            raise ValueError("Освободите место для локальной записи.")
        self.recording.set()

    def acquire(self):
        src = None
        try:
            src = self.factory()
            while not self.stop.is_set():
                f = src.read()
                if f is None:
                    break
                if self.mirror:
                    f.image = np.ascontiguousarray(f.image[:, ::-1])
                self.stats["received"] += 1
                if self.sensor:
                    self.stats["estimated_gaps"] += max(
                        0, round((f.time - self.sensor[-1]) * self.fps) - 1
                    )
                self.sensor.append(f.time)
                self.decoded.append(monotonic())
                rec = self.recording.is_set()
                if rec:
                    try:
                        self.archive.put_nowait(f)
                    except Full:
                        self.stats["missed_recording"] += 1
                try:
                    self.latest.put_nowait((f, rec))
                except Full:
                    try:
                        self.latest.get_nowait()
                        self.stats["missed_inference"] += 1
                    except Empty:
                        pass
                    self.latest.put_nowait((f, rec))
        except Exception as exc:
            self.error = exc
        finally:
            self.stop.set()
            if src is not None:
                src.close()

    def encode(self):
        writer = None
        try:
            while (
                not self.stop.is_set()
                or not self.archive.empty()
                or self.camera.is_alive()
            ):
                try:
                    f = self.archive.get(timeout=0.1)
                except Empty:
                    continue
                if (
                    self.stats["written"] % 60 == 0
                    and shutil.disk_usage(self.path.parent).free < 150_000_000
                ):
                    raise OSError("Заканчивается место. Запись остановлена.")
                if writer is None:
                    writer = Writer(self.path, f, self.fps)
                writer.write(f)
                self.stats["written"] += 1
        except Exception as exc:
            self.stop.set()
            self.error = exc
        finally:
            if writer:
                try:
                    writer.close()
                except Exception as exc:
                    self.error = exc

    def run(self, model=None):
        reader = Reader(self.ex, self.people, self.swap, model)
        self.camera = threading.Thread(target=self.acquire)
        encoder = threading.Thread(target=self.encode)
        moment = deque(
            maxlen=max(500, round(13 * self.fps)) if self.ex in CALISTHENICS else 500
        )
        counts = [0] * len(self.people)
        until = [-1.0] * len(self.people)
        tip = ""
        valid = 0
        check = -1
        self.camera.start()
        encoder.start()
        try:
            while not self.stop.is_set():
                try:
                    f, recorded = self.latest.get(timeout=0.15)
                except Empty:
                    continue
                pose, issues, warnings, good = reader.read(f)
                now = monotonic()
                self.pose.append(now)
                fps = rate(self.sensor)
                ok, note = frequency(self.ex, fps)
                if len(self.sensor) < 8:
                    issues.append("Измеряю частоту…")
                elif note:
                    (warnings if ok else issues).append(note)
                valid = valid + 1 if not issues else 0
                self.ready = valid >= 4
                self.stats.update(
                    camera_fps=fps,
                    decoded_fps=rate(self.decoded),
                    pose_fps=rate(self.pose),
                    ui_fps=rate(self.ui),
                    latency_ms=(now - f.received) * 1000,
                    size=f.size,
                )
                if recorded:
                    moment.append((f.time, pose))
                    if (
                        len(moment) >= 7
                        and f.time - check > 0.18
                        and (
                            self.ex == "pushup"
                            or frequency(self.ex, rate(self.pose))[0]
                        )
                    ):
                        check = f.time
                        t, p = map(np.asarray, zip(*moment))
                        groups = [
                            segments(self.ex, t, p[:, i], person, preview=True)
                            for i, person in enumerate(self.people)
                        ]
                        for i, seq in enumerate(groups):
                            # Подождать стабилизации рук при возврате, иначе
                            # текущая граница окна выдаёт незаконченный повтор.
                            delay = 0.30 if self.ex in CALISTHENICS else 0
                            recent = [
                                r
                                for r in seq
                                if r.times()[1] > until[i] + 0.08
                                and f.time - r.time[-1] >= delay
                            ]
                            if recent:
                                counts[i] += len(recent)
                                until[i] = recent[-1].times()[1]
                                if (
                                    self.ex == "pushup"
                                    and not frequency(self.ex, rate(self.pose))[0]
                                ):
                                    tip = "Предварительный счёт · полный разбор после остановки"
                                    continue
                                groups[i] = recent
                                result = annotated(evaluate(self.ex, groups, self.ref))[
                                    "people"
                                ][i][-1]
                                focus = result["focus"]
                                tip = (
                                    "AB"[i]
                                    + " · "
                                    + (
                                        focus["advice"]
                                        if focus
                                        else (
                                            "Нет важных замечаний."
                                            if reliable(result)
                                            else "Проверьте видимость суставов."
                                        )
                                    )
                                )
                    elif not frequency(self.ex, rate(self.pose))[0]:
                        tip = "Полный разбор после остановки"
                self.output.append(
                    (
                        f.image,
                        pose,
                        issues,
                        warnings,
                        counts.copy(),
                        tip,
                        self.stats.copy(),
                    )
                )
        finally:
            self.stop.set()
            self.camera.join()
            encoder.join()
            reader.close()
        if self.error:
            raise ValueError(
                f"Поток остановлен. Проверьте устройство, режим и кабель. {self.error}"
            ) from self.error
        return self.stats.copy()
