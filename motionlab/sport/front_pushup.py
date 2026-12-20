"""Фронтальная проекция одного спортсмена. Координаты в пикселях, PTS в секундах."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from .catalog import CATALOG
from .motion import Rep, angle, norm


def arms(pose, size):
    """Сохраняем только измеренные точки верхних конечностей."""
    p = np.zeros((33, 4), dtype="f")
    if pose is None:
        return p
    arm = pose[11:17]
    xy = arm[:, :2] / size
    if not np.isfinite(arm).all() or xy.min() < 0.01 or xy.max() > 0.99:
        return p
    shoulder = arm[0, :2] - arm[1, :2]
    width = abs(shoulder[0])
    if (
        arm[:, 3].min() < 0.5
        or width < max(32, min(size) * 0.10)
        or abs(shoulder[1]) > 0.45 * width
        or abs(arm[4, 0] - arm[5, 0]) < 0.15 * width
        or shoulder[0] * (arm[4, 0] - arm[5, 0]) <= 0
    ):
        return p
    p[11:17] = arm
    return p


def cycles(t, poses):
    """Высота плеч над неподвижными кистями и сгибание обеих рук."""
    found = []
    ix = np.flatnonzero(poses[:, 11:17, 3].min(1) >= 0.5)
    for group in np.split(ix, np.flatnonzero(np.diff(t[ix]) > 0.15) + 1):
        if len(group) < 9:
            continue
        times = t[group]
        dt = np.median(np.diff(times))
        if dt > 1.04 / CATALOG["pushup"].min_fps:
            continue
        p = poses[group, 11:17]
        s, e, w = np.split(p[:, :, :2], 3, axis=1)
        w = median_filter(w, (3, 1, 1), mode="nearest")
        length = np.median(norm(s - e) + norm(e - w))
        if length < 40:
            continue
        height = (w[:, :, 1] - s[:, :, 1]) / length * 100
        y = gaussian_filter1d(-height.mean(1), max(0.6, 0.05 / dt))
        elbows = gaussian_filter1d(angle(s - e, w - e), 1, axis=0)
        peaks = find_peaks(y, prominence=22, distance=max(1, int(0.45 / dt)))[0]
        for i, z in enumerate(peaks):
            lo = peaks[i - 1] if i else 0
            hi = peaks[i + 1] if i + 1 < len(peaks) else len(y) - 1
            a = lo + np.flatnonzero(y[lo:z] <= y[lo:z].min() + 4)[-1]
            b = z + np.flatnonzero(y[z : hi + 1] <= y[z : hi + 1].min() + 4)[0]
            sl = slice(a, b + 1)
            duration = np.diff(times[[a, z, b]])
            if (
                min(z - a, b - z) < 4
                or duration.min() < 0.16
                or duration.max() > 6
                or b - a + 1 < 0.8 * (group[b] - group[a] + 1)
                or max(y[a], y[b]) > -48
                or abs(y[a] - y[b]) > 24
                or y[z] - max(y[a], y[b]) < 22
                or np.min(np.minimum(height[a], height[b]) - height[z]) < 15
                or np.min(np.minimum(elbows[a], elbows[b]) - elbows[z]) < 18
                or np.min(elbows[[a, b]]) < 115
                or np.max(norm(w[sl] - np.median(w[sl], axis=0))) > 0.22 * length
                or np.max(norm(np.diff(s[sl], axis=0))) > 0.55 * length
            ):
                continue
            # Одна измеренная характеристика формы, без фиктивных значений таза.
            values = (y[sl] - y[a])[:, None]
            found.append(
                Rep(
                    times[sl],
                    values,
                    int(z - a),
                    len(values),
                    float(p[sl, :, 3].mean()),
                    front=True,
                )
            )
    return found


def extract(clip, start, stop, mirror, progress, cancel):
    """Второй проход по центру кадра, когда боковой анализ не нашёл цикла."""
    from ..vision import Pose
    from . import ROOT
    from .quality import image_quality
    from .video import frames

    detector = Pose(ROOT / "pose.task", num_poses=1)
    prev = None
    samples = []
    times = []
    try:
        for i, frame in enumerate(frames(clip, start, stop, mirror)):
            if cancel():
                raise InterruptedError("Анализ остановлен")
            bad, _, prev = image_quality(frame.image, prev)
            h, w = frame.image.shape[:2]
            left = max(0, (w - h) // 2)
            center = np.ascontiguousarray(frame.image[:, left : w - left])
            pose = detector.detect(center, frame.time)
            if pose is not None:
                pose[:, 0] += left
            point = arms(None if bad else pose, (w, h))
            times.append(frame.time)
            samples.append(point)
            if progress and i % 4 == 0:
                progress(
                    (frame.time - start) / (stop - start),
                    frame.image,
                    point[None],
                    ["Проверяю руки и плечи спереди"],
                )
    finally:
        detector.close()
    return np.asarray(times), np.asarray(samples)
