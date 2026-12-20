"""Одна схема извлечения движений для тренировки и пользовательского образца."""

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from time import monotonic

import cv2 as cv
import numpy as np

from ..vision import Pose
from . import ROOT, VERSION
from .advice import annotated
from .compare import evaluate
from .motion import Rep, prepare_reference, segments
from .people import Tracker
from .quality import image_quality, pose_quality, summarize
from .video import frames


@dataclass
class Capture:
    t: np.ndarray
    poses: np.ndarray
    quality: dict
    clip: dict
    observed: np.ndarray | None = None

    front_reps: list[Rep] | None = None

    def save(self, path):
        with open(path, "wb") as file:
            np.savez_compressed(
                file,
                t=self.t,
                poses=self.poses.astype("f"),
                observed_confidence=self.observed
                if self.observed is not None
                else self.poses[..., 3],
            )


def load_tracks(path):
    with np.load(path, allow_pickle=False) as d:
        return d["t"], d["poses"]


class Reader:
    def __init__(self, ex, people, swap=False, model=None):
        self.ex, self.people = ex, people
        self.model = model or Pose(ROOT / "pose.task", num_poses=len(people) + 1)
        self.track = Tracker(len(people), swap)
        self.prev = None

    def close(self):
        self.model.close()

    def read(self, f):
        raw = f.image
        bad, warnings, self.prev = image_quality(raw, self.prev)
        scale = min(1.0, 960 / max(f.size))
        if scale < 1:
            raw = cv.resize(raw, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        detections = self.model.detect_all(raw, f.time)
        for p in detections:
            p[:, :2] /= scale
        ordered = self.track.update(f.time, detections)
        if self.track.issue:
            bad.append(self.track.issue)
        poses = np.zeros((len(self.people), 33, 4), dtype="f")
        self.observed = np.zeros(poses.shape[:2], dtype="f")
        issues = list(bad)
        valid = []
        for i, (person, p) in enumerate(zip(self.people, ordered, strict=True)):
            issue = pose_quality(self.ex, person, p, f.size)
            if issue and not bad:
                issues.append(f"{'AB'[i]} · {issue}")
            valid.append(not issue and not bad)
            if p is not None:
                self.observed[i] = p[:, 3]
                poses[i] = p
                if not valid[-1]:
                    poses[i, :, 3] = 0
        return poses, issues, warnings, valid


def scan(
    clip,
    ex,
    people,
    start=0,
    end=None,
    mirror=False,
    swap=False,
    progress=None,
    cancel=lambda: False,
    model=None,
    front_fallback=False,
    template=False,
):
    stop = end or clip.duration
    before = monotonic()
    reader = Reader(ex, people, swap, model)
    problems = Counter()
    warnings = set()
    times, poses, valid, observed = [], [], [], []
    last = 0
    try:
        for f in frames(clip, start, stop, mirror):
            if cancel():
                raise InterruptedError("Анализ остановлен")
            pose, issues, notes, good = reader.read(f)
            problems.update(issues)
            warnings.update(notes)
            times.append(f.time)
            poses.append(pose)
            observed.append(reader.observed)
            valid.append(good)
            if progress and monotonic() - last > 0.12:
                progress((f.time - start) / (stop - start), f.image, pose, issues)
                last = monotonic()
    finally:
        reader.close()
    if len(times) < 6:
        raise ValueError(
            "Слишком короткий фрагмент. Захватите весь повтор и исходную позу."
        )
    dt = np.diff(times)
    fps = 1 / np.mean(dt)
    quality = summarize(ex, fps, problems, sorted(warnings), valid)
    poses = np.asarray(poses)
    if ex == "pushup" and not quality["ok"]:
        from .quality import frequency

        # Вход в кадр и подготовка камеры не должны блокировать пригодный
        # повтор. Сохраняем исходную долю видимых кадров в отчёте.
        if frequency(ex, fps)[0] and all(
            segments(ex, times, poses[:, i], person) for i, person in enumerate(people)
        ):
            quality["ok"] = True
            quality["warnings"].append(
                "Для разбора выбраны полные отжимания. Пропуски вне повторов исключены."
            )
    front_reps = None
    if ex == "pushup" and front_fallback and len(people) == 1 and model is None:
        from .front_pushup import cycles, extract
        from .quality import frequency

        if frequency(ex, fps)[0] and not segments(ex, times, poses[:, 0], people[0]):
            ft, fp = extract(clip, start, stop, mirror, progress, cancel)
            candidates = cycles(ft, fp)
            if candidates:
                # Один непрерывный образец. Не склеиваем разные планы ролика.
                best = max(candidates, key=lambda r: r.confidence)
                front_reps = [best] if template else candidates
                start, stop = (
                    float(front_reps[0].time[0]),
                    float(front_reps[-1].time[-1]),
                )
                selected = (ft >= start) & (ft <= stop)
                times, poses = ft[selected], fp[selected, None]
                observed = poses[..., 3].copy()
                dt = np.diff(times)
                quality = dict(
                    ok=True,
                    front=True,
                    fps=float(1 / np.mean(dt)),
                    coverage=[float(np.mean(poses[:, 0, 11, 3] >= 0.5))],
                    problems=[],
                    warnings=[
                        "Вид спереди. Скелет показывает руки и плечи. Таз и ноги не оцениваются."
                    ],
                )
    quality.update(
        frames=len(times),
        max_gap=float(max(dt)),
        processed_hz=len(times) / (monotonic() - before),
        variable=bool(np.ptp(dt) > max(0.0011, 0.05 * np.median(dt))),
    )
    return Capture(
        np.array(times),
        poses,
        quality,
        dict(**asdict(clip), start=start, stop=stop, mirror=mirror, swap=swap),
        np.asarray(observed),
        front_reps,
    )


def check(cap):
    if not cap.quality["ok"]:
        raise ValueError(
            "Недостаточно достоверных данных. "
            + " ".join(cap.quality["problems"][:3])
            + " Выберите другой отрезок или повторите съёмку."
        )


def reference(cap, ex, people, name):
    check(cap)
    item = prepare_reference(
        ex,
        cap.t,
        cap.poses,
        people,
        dict(
            name=name,
            note="Ваш видеообразец · без независимой проверки",
            source=cap.clip["path"],
        ),
        front_reps=cap.front_reps,
    )
    item.update(
        clip=cap.clip,
        quality=cap.quality,
        date=datetime.now().isoformat(timespec="seconds"),
        version=VERSION,
    )
    return item


def analyze(cap, ex, people, ref):
    if len(people) != ref["count"] or ref["ex"] != ex:
        raise ValueError(
            "Для этого образца требуется другое упражнение или число участников."
        )
    if not cap.quality["ok"] and max(cap.quality["coverage"]) < 0.6:
        check(cap)
    reps = []
    for j, a in enumerate(people):
        available = cap.quality["coverage"][j] >= 0.6 or (
            ex == "pushup" and cap.quality["ok"]
        )
        if ex == "pushup" and cap.front_reps:
            reps.append(cap.front_reps)
        else:
            reps.append(segments(ex, cap.t, cap.poses[:, j], a) if available else [])
    from .quality import frequency

    if not frequency(ex, cap.quality["fps"])[0]:
        check(cap)
    out = annotated(evaluate(ex, reps, ref))
    out.update(
        clip=cap.clip,
        quality=cap.quality,
        ex=ex,
        athletes=[a.data() for a in people],
        date=datetime.now().isoformat(timespec="seconds"),
        version=VERSION,
        ref=ref["meta"],
        ref_clip=ref.get("clip"),
        ref_id=ref.get("id"),
    )
    return out
