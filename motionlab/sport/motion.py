"""Проекция изображения XY, время от первого PTS. Все сравнения вне Qt."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .catalog import CALISTHENICS, CATALOG, required
from .people import Athlete


def norm(a):
    return np.maximum(1e-8, np.linalg.norm(a, axis=-1))


def angle(a, b):
    return np.degrees(
        np.arccos(np.clip(np.sum(a * b, axis=-1) / norm(a) / norm(b), -1, 1))
    )


def features(ex, p, person):
    """Поворот в плоскости сохраняет углы. Вертикаль кадра задаёт наклон."""
    p = p[:, :, :2]
    s, e, w, h, foot = [p[:, i : i + 2] for i in (11, 13, 15, 23, 27)]
    spine = (s - h).mean(axis=1)
    lean = angle(spine, np.array([0.0, -1.0]))
    if ex == "jacks":
        arms = angle(e - s, h - s)
        # Угол между направлениями ног. При наличии размеров компенсируем
        # долю ширины таза через длину ноги, измеренную в ширинах плеч.
        ratio = person.leg_ratio()
        if ratio:
            dx = np.abs((foot - h)[:, :, 0])
            lengths = ratio * np.median(norm(s[:, 0] - s[:, 1]))
            spread = np.degrees(np.arcsin(np.clip(dx / lengths, 0, 1))).sum(axis=1)
        else:
            spread = angle(foot[:, 0] - h[:, 0], foot[:, 1] - h[:, 1])
        return np.column_stack(
            [arms.mean(axis=1), spread, abs(arms[:, 0] - arms[:, 1]), lean]
        )
    i = person.side(ex)
    a = e[:, i] - s[:, i]
    b = w[:, i] - e[:, i]
    ratio = person.arm_ratio()
    if ratio is None:
        ratio = norm(a) / (norm(a) + norm(b))
    reach = norm(
        a / norm(a)[:, None] * np.asarray(ratio).reshape(-1, 1)
        + b / norm(b)[:, None] * (1 - np.asarray(ratio).reshape(-1, 1))
    )
    guard = (s[:, 1 - i, 1] - w[:, 1 - i, 1]) / norm(spine)
    return np.column_stack([angle(-a, b), reach * 100, lean, guard * 100])


@dataclass
class Rep:
    time: np.ndarray
    values: np.ndarray
    peak: int
    count: int
    confidence: float
    symmetry: list | None = None
    front: bool = False

    def times(self):
        return [float(v) for v in self.time[[0, self.peak, -1]]]

    def data(self):
        return dict(
            time=self.time.tolist(),
            values=self.values.tolist(),
            peak=int(self.peak),
            count=self.count,
            confidence=self.confidence,
            symmetry=self.symmetry,
            **({"front": True} if self.front else {}),
        )

    @classmethod
    def load(cls, entry):
        return cls(
            np.asarray(entry["time"]),
            np.asarray(entry["values"]),
            entry["peak"],
            entry["count"],
            entry["confidence"],
            entry.get("symmetry"),
            entry.get("front", False),
        )


def segments(ex, t, pose, person=None, *, preview=False):
    """Непрерывные участки с полным набором суставов. Потери не заполняются."""
    person = person or Athlete()
    profile = CATALOG[ex]
    t = np.asarray(t, dtype=float)
    if len(t) < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Нужно больше кадров с возрастающими метками")
    if ex in CALISTHENICS:
        from .calisthenics import cycles

        return cycles(ex, t, pose, person, preview=preview)
    ids = list(required(ex, person))
    p = pose[:, ids]
    conf = np.min(p[:, :, 3], axis=1)
    valid = np.isfinite(p).all(axis=(1, 2)) & (conf >= 0.50)
    # Отброс одиночного выброса, если две соседние позы согласованы.
    spine = norm((pose[:, 11:13, :2] - pose[:, 23:25, :2]).mean(axis=1))
    xy = p[:, :, :2]
    adj = np.max(norm(np.diff(xy, axis=0)), axis=1)
    across = np.max(norm(xy[2:] - xy[:-2]), axis=1)
    bad = (np.minimum(adj[:-1], adj[1:]) > spine[1:-1] * 0.65) & (
        across < 0.24 * spine[1:-1]
    )
    valid[1:-1] &= ~(bad & valid[2:] & valid[:-2])
    ix = np.flatnonzero(valid)
    reps = []
    limit = 1.65 / profile.min_fps
    for group in np.split(
        ix, np.flatnonzero((np.diff(t[ix]) > limit) | (np.diff(ix) > 1)) + 1
    ):
        if len(group) < 7:
            continue
        times = t[group]
        dt = np.median(np.diff(times))
        if dt > 1.04 / profile.min_fps:
            continue
        y = features(ex, pose[group], person)
        if not np.isfinite(y).all():
            continue
        # Симметричное взвешивание без сдвига, только внутри известной серии.
        if dt < 0.019:
            y[1:-1] = 0.2 * y[:-2] + 0.6 * y[1:-1] + 0.2 * y[2:]
        jack = ex == "jacks"
        height, base, prom, span = (85, 48, 42, 2.4) if jack else (98, 80, 30, 1.5)
        signal = y[:, 0]
        peaks = find_peaks(
            signal,
            height=height,
            prominence=prom,
            distance=max(1, int((0.34 if jack else 0.18) / dt)),
        )[0]
        last = 0
        for k in peaks:
            before = np.flatnonzero(signal[last:k] < base)
            after = np.flatnonzero(signal[k + 1 :] < base)
            if not len(before) or not len(after):
                continue
            a = last + before[-1]
            b = k + 1 + after[0]
            if (
                min(k - a, b - k) < 2
                or max(times[k] - times[a], times[b] - times[k]) > span
            ):
                continue
            if min(times[k] - times[a], times[b] - times[k]) < 0.045:
                continue
            # Исключить объединение двух пиков при неполном возврате.
            if np.count_nonzero((peaks >= a) & (peaks <= b)) != 1:
                continue
            last = b
            reps.append(
                Rep(
                    times[a : b + 1],
                    y[a : b + 1],
                    int(k - a),
                    int(b - a + 1),
                    float(np.mean(conf[group[a : b + 1]])),
                )
            )
    return reps


def prepare_reference(ex, t, poses, athletes, meta, *, front_reps=None):
    if poses.shape[1] != len(athletes) or len(athletes) not in CATALOG[ex].counts:
        raise ValueError("Количество спортсменов должно совпадать с образцом.")
    people = []
    for i, person in enumerate(athletes):
        if ex == "pushup" and front_reps and len(athletes) == 1:
            reps = front_reps
            meta["note"] = (
                "Вид спереди · только плечи и темп. При боковой съёмке сравнивается только темп."
            )
        else:
            reps = segments(ex, t, poses[:, i], person)
        if not reps and ex == "pushup":
            raise ValueError(
                f"Участник {'AB'[i]} · не видно полного отжимания. "
                "Выберите фрагмент сбоку от верхнего упора до возврата вверх. "
                "В кадре должны оставаться плечо, локоть, кисть, таз и стопа с одной стороны."
            )
        if not reps:
            raise ValueError(
                f"В образце у участника {'AB'[i]} нет полного повтора. Проверьте ракурс, руку, видимость и темп."
            )
        people.append([r.data() for r in reps])
    return dict(
        ex=ex,
        count=len(people),
        meta=meta,
        people=people,
        athletes=[a.data() for a in athletes],
    )


def standard(ex, count, key=None):
    from .catalog import builtin

    return prepare_reference(ex, *builtin(ex, count, key))
