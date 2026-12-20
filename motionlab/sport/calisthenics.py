"""Полные циклы относительно неподвижных кистей. XY в пикселях, y вниз, PTS в с."""

import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d, median_filter

from .catalog import CATALOG


def chain(side):
    return [j + side for j in (11, 13, 15, 23, 25, 27)]


def push_chain(side):
    # Наклон и линия таза измеряются по плечу, тазу и лодыжке.
    return [j + side for j in (11, 13, 15, 23, 27)]


def visibility(p, joints=chain):
    return np.stack([np.min(p[..., joints(i), 3], axis=-1) for i in (0, 1)], axis=-1)


def view_ok(ex, p):
    s, h = (p[i : i + 2, :2].mean(0) for i in (11, 23))
    length = np.linalg.norm(s - h)
    width = np.linalg.norm(p[11, :2] - p[12, :2])
    if length < 1:
        return False
    if ex == "pushup":
        return abs(s[0] - h[0]) > 0.72 * length and width < 0.56 * length
    return h[1] - s[1] > 0.72 * length and width > 0.31 * length


def symmetry(p, scale):
    # Только наблюдаемая разница вертикального хода плеч относительно опор.
    if (
        visibility(p).min() < 0.7
        or np.min(np.linalg.norm(p[:, 11, :2] - p[:, 12, :2], axis=1)) < 0.18 * scale
    ):
        return None
    gap = p[:, 11:13, 1] - p[:, 15:17, 1]
    diff = abs(np.diff(gap - gap[:1], axis=1).ravel()) * 100 / scale
    return gaussian_filter1d(diff, 1.0)


def stable_support(point, wrist, torso):
    return (
        np.max(abs(point[:, 1] - wrist[:, 1])) <= 0.65 * torso
        and np.ptp(point[:, 0]) <= 0.4 * torso
    )


def cycles(ex, t, pose, person, *, preview=False):
    from .motion import Rep, angle, norm

    push = ex == "pushup"
    fps = CATALOG[ex].min_fps
    if push and preview:
        # Частота поз в Live может быть ниже частоты записи. Разбор файла
        # по-прежнему использует полный поток и требования каталога.
        fps = 8
    joints = push_chain if push else chain
    vis = visibility(pose, joints)
    valid = np.array([view_ok(ex, p) for p in pose])
    valid &= np.isfinite(pose[:, joints(0) + joints(1)]).all(axis=(1, 2))
    valid &= pose[:, [11, 12, 23, 24], 3].min(1) >= 0.5
    candidates = []
    # При потере дальней руки не склеиваем разные стороны в один ряд.
    for sides in [[0], [1]] if push else [[0, 1]]:
        conf = vis[:, sides].min(1)
        ix = np.flatnonzero(valid & (conf >= 0.5))
        breaks = (np.diff(ix) > 1) | (np.diff(t[ix]) > 1.65 / fps)
        if push:
            # Короткие выпадения детектора не обрывают цикл. Измерения
            # и метки времени сохраняем только для реально видимых поз.
            breaks = np.diff(t[ix]) > max(0.15, 1.65 / fps)
        for group in np.split(ix, np.flatnonzero(breaks) + 1):
            if len(group) < 9:
                continue
            times = t[group]
            dt = np.median(np.diff(times))
            if dt > 1.04 / fps:
                continue
            p = pose[group]
            if push:
                # Один выброс лодыжки при MJPEG разрушал размах опоры.
                # Только внутри непрерывной серии, без заполнения пропусков.
                wrist = 15 + sides[0]
                p[:, wrist, :2] = median_filter(
                    p[:, wrist, :2], size=(3, 1), mode="nearest"
                )
                ankle = 27 + sides[0]
                p[:, ankle, :2] = median_filter(
                    p[:, ankle, :2], size=(3, 1), mode="nearest"
                )
            s, e, w, h, k, f = [
                p[:, np.array(sides) + j, :2] for j in (11, 13, 15, 23, 25, 27)
            ]
            torso = np.median(norm(s - h))
            upper, lower = norm(e - s), norm(w - e)
            ratio = person.arm_ratio()
            arm = (
                np.median(upper + lower)
                if ratio is None
                else np.median(lower) / (1 - ratio)
            )
            if (
                min(torso, arm) < 1
                or np.median(upper) < 0.12 * torso
                or np.median(lower) < 0.12 * torso
            ):
                continue
            elbow = angle(s - e, w - e).mean(1)
            s, e, w, h, k, f = [v.mean(1) for v in (s, e, w, h, k, f)]
            # Высота относительно кисти, а не головы. Сигнал растёт к вершине.
            gap = (w[:, 1] - s[:, 1]) * (1 if push else -1)
            signal = gaussian_filter1d(-gap / arm * 100, max(0.6, 0.05 / dt))
            peaks = find_peaks(signal, prominence=22, distance=max(1, int(0.45 / dt)))[
                0
            ]
            for i, z in enumerate(peaks):
                left = peaks[i - 1] if i else 0
                right = peaks[i + 1] if i + 1 < len(peaks) else len(group) - 1
                if push:
                    # Исключаем подготовку к упору и уход из кадра.
                    left = max(left, np.searchsorted(times, times[z] - 6))
                    right = min(
                        right, np.searchsorted(times, times[z] + 6, side="right") - 1
                    )
                a, b = (edge(signal, elbow, z, end, push) for end in (left, right))
                if a is None or b is None:
                    continue
                durations = np.diff(times[[a, z, b]])
                if (
                    durations.min() < 0.16
                    or durations.max() > 6
                    or min(z - a, b - z) < 4
                ):
                    continue
                sl = slice(a, b + 1)
                if push and len(times[sl]) < 0.8 * (group[b] - group[a] + 1):
                    continue
                if (
                    max(signal[a], signal[b]) > -48
                    or elbow[z] > 141
                    or min(elbow[a], elbow[b]) - elbow[z] < 22
                    or signal[z] - max(signal[a], signal[b]) < 22
                    or abs(signal[b] - signal[a]) > 24
                ):
                    continue
                wrists = p[sl][:, np.array(sides) + 15, :2]
                if np.max(norm(wrists - np.median(wrists, axis=0))) > 0.30 * torso:
                    continue
                if (
                    np.max(
                        norm(
                            np.diff(
                                p[sl][:, [k for j in sides for k in joints(j)], :2],
                                axis=0,
                            )
                        )
                    )
                    > 0.55 * torso
                ):
                    continue
                shoulders, hips, feet = s[sl], h[sl], f[sl]
                if push:
                    dx = feet[:, 0] - shoulders[:, 0]
                    if np.min(abs(dx)) < 1.38 * torso:
                        continue

                    if not stable_support(feet, w[sl], torso):
                        # Лодыжка приподнята и поворачивается вокруг носка.
                        # Проверяем саму опору, не меняя измерения линии таза.
                        toe = p[sl, 31 + sides[0]]
                        if not np.isfinite(toe).all() or toe[:, 3].min() < 0.5:
                            continue
                        contact = median_filter(
                            toe[:, :2],
                            size=(2 * round(0.08 / dt) + 1, 1),
                            mode="nearest",
                        )
                        if (
                            np.max(norm(contact - feet)) > 0.6 * torso
                            or np.median(contact[:, 1] - feet[:, 1]) <= 0
                            or not stable_support(contact, w[sl], torso)
                        ):
                            continue
                    line = (
                        shoulders[:, 1]
                        + (feet[:, 1] - shoulders[:, 1])
                        * (hips[:, 0] - shoulders[:, 0])
                        / dx
                    )
                    body = [
                        (hips[:, 1] - line) * 100 / torso,
                        np.degrees(
                            np.arctan2(
                                hips[:, 1] - shoulders[:, 1],
                                abs(hips[:, 0] - shoulders[:, 0]),
                            )
                        ),
                    ]
                else:
                    if np.min(f[sl, 1] - h[sl, 1]) < 0.52 * torso:
                        continue
                    offset = hips[:, 0] - w[sl, 0]
                    # Фиксированный наклон не засчитывается как раскачивание.
                    legs = p[sl, :, :2][:, [25, 26, 27, 28]] - hips[:, None, :]
                    body = [
                        angle(shoulders - hips, [0.0, -1.0]),
                        abs(offset - offset[0]) * 100 / torso,
                        norm(legs - legs[0]).max(1) * 100 / torso,
                    ]
                values = np.column_stack(
                    [signal[sl] - signal[a], elbow[sl], *body, elbow[sl]]
                )
                values[:, 1:] = gaussian_filter1d(
                    values[:, 1:], max(0.5, 0.035 / dt), axis=0
                )
                sym = symmetry(p[sl], torso)
                candidates.append(
                    Rep(
                        times[sl],
                        values,
                        int(z - a),
                        len(values),
                        float(conf[group[sl]].mean()),
                        None if sym is None else sym.tolist(),
                    )
                )
    selected = []
    for r in sorted(candidates, key=lambda x: -x.confidence):
        if all(
            r.time[r.peak] < q.time[0] or r.time[r.peak] > q.time[-1] for q in selected
        ):
            selected.append(r)
    return sorted(selected, key=lambda x: x.time[0])


def edge(y, elbow, z, end, push=False):
    """Ближайшее к вершине возвращение в окрестность локальной позиции опоры."""
    ix = np.arange(z, end + np.sign(end - z), np.sign(end - z))
    if push:
        # Возврат подтверждается одновременно высотой плеча и разгибанием.
        # При боковой проекции локоть может не достигать 137 градусов.
        ix = ix[elbow[ix] >= max(120, elbow[z] + 22)]
        if not len(ix):
            return None
        return int(ix[y[ix] <= y[ix].min() + 4][0])
    low = y[ix].min()
    near = ix[(y[ix] <= low + 4) & (elbow[ix] >= 137)]
    return int(near[0]) if len(near) else None
