"""Два независимых пути DTW с фиксированной вершиной. Реальное время оценивается отдельно."""

import numpy as np

from .catalog import CATALOG
from .motion import Rep


def grid(r, phase):
    a, b = r.times()[phase : phase + 2]
    t = np.linspace(a, b, 21)
    return t, np.column_stack([np.interp(t, r.time, v) for v in r.values.T])


def path(x, y):
    # Диагональ с коридором ±20% длительности фазы. Недиагональный шаг имеет цену.
    n = len(x)
    cost = np.full((n + 1, n + 1), np.inf)
    cost[0, 0] = 0
    prev = {}
    for i in range(1, n + 1):
        for j in range(max(1, i - 4), min(n, i + 4) + 1):
            v, a, b = min(
                (cost[i - 1, j - 1], i - 1, j - 1),
                (cost[i - 1, j] + 0.08, i - 1, j),
                (cost[i, j - 1] + 0.08, i, j - 1),
            )
            cost[i, j] = v + abs(x[i - 1] - y[j - 1])
            prev[i, j] = a, b
    i = j = n
    points = []
    while i or j:
        points.append((i - 1, j - 1))
        i, j = prev[i, j]
    return np.array(points[::-1]).T


def compare(ex, r, ref):
    cfg = CATALOG[ex]
    a, b = r.times(), ref.times()
    front = ex == "pushup" and (r.front or ref.front)
    mixed = front and r.front != ref.front
    aligned = []
    for phase in (0, 1):
        tx, x = grid(r, phase)
        ty, y = grid(ref, phase)
        if mixed:
            i = j = np.arange(21)
        else:
            i, j = path(x[:, 0] / cfg.features[0][2], y[:, 0] / cfg.features[0][2])
        for k in range(21):
            if phase and k == 0:
                continue
            matches = np.array([k]) if k in (0, 20) else j[i == k]
            aligned.append((tx[k], ty[matches].mean(), x[k], y[matches].mean(0)))
    ts, tr, x, y = map(np.asarray, zip(*aligned))
    metrics = []
    spatial = len(cfg.features) - 2
    for i, (name, unit, tol, weight) in enumerate(cfg.features):
        if i < spatial and front and (mixed or i != 0):
            continue
        if i < spatial:
            diff = x[:, i] - y[:, i]
            if name == "Сгибание рук":
                diff = diff.copy()
                diff[:4] = diff[-4:] = 0
            if name == "Разгибание рук":
                diff = diff.copy()
                diff[1:-1] = 0
            err = float(np.sqrt(np.mean(diff**2)))
            peak = int(np.argmax(abs(diff)))
            if name in ("Опускание плеч", "Высота подъёма"):
                peak = 20  # Амплитуда определяется в точке смены фаз.
                err = float(abs(diff[peak]))
            at = float(ts[peak])
            value, target = float(x[peak, i]), float(y[peak, i])
            stage = 1 if abs(peak - 20) <= 2 else (0 if peak < 20 else 2)
            sustained = (
                np.convolve(abs(diff) > tol, np.ones(4), mode="valid").max() >= 4
            )
            issue = bool(err > tol or sustained)
            if name in ("Опускание плеч", "Высота подъёма"):
                issue = err > tol
            if name == "Разгибание рук":
                err = float(abs(diff[peak]))
                issue = err > tol
                if peak == 0:
                    stage = -1
        else:
            h = i - spatial
            value = a[h + 1] - a[h]
            target = b[h + 1] - b[h]
            err = abs(value - target)
            at = a[h + 1]
            stage = 2 * h
            issue = err > tol
        score = 100 * 2 ** (-((err / tol) ** 2))
        metrics.append(
            dict(
                name=name,
                unit=unit,
                tolerance=tol,
                weight=weight,
                error=err,
                score=score,
                at=at,
                phase=cfg.phases[stage] if stage >= 0 else "Исходное положение",
                value=value,
                target=target,
                issue=issue,
            )
        )

    def weighted(items):
        return sum(m["score"] * m["weight"] for m in items) / sum(
            m["weight"] for m in items
        )

    return dict(
        score=weighted(metrics),
        shape=None if mixed else weighted(metrics[:-2]),
        tempo=weighted(metrics[-2:]),
        **({"front": True} if front else {}),
        metrics=metrics,
        times=a,
        reference_times=b,
        alignment=np.column_stack([ts, tr]).tolist(),
        confidence=r.confidence,
        reference_confidence=ref.confidence,
        symmetry=(
            dict(
                value=max(r.symmetry),
                at=float(r.time[np.argmax(r.symmetry)]),
                target=max(ref.symmetry) if ref.symmetry else None,
            )
            if r.symmetry and not front
            else None
        ),
        frames=r.count,
        amplitude=float(r.values[r.peak, 0]),
        angular_speed=(
            float((r.values[r.peak, 0] - r.values[0, 0]) / (a[1] - a[0]))
            if r.peak >= 4 and ex not in ("pushup", "pullup")
            else None
        ),
    )


def evaluate(ex, reps, reference):
    if ex != reference["ex"] or len(reps) != reference["count"]:
        raise ValueError("Число участников и упражнение должны совпадать с образцом.")
    result = []
    for seq, examples in zip(reps, reference["people"], strict=True):
        refs = [Rep.load(e) for e in examples]
        # Центральный пример по длительности фиксируется до сравнения.
        chosen = sorted(refs, key=lambda r: r.time[-1] - r.time[0])[
            (len(refs) - 1) // 2
        ]
        result.append([compare(ex, r, chosen) for r in seq])
    sync = []
    if len(reps) == 2:

        def lags(groups):
            free = list(groups[1])
            for i, r in enumerate(groups[0]):
                if not free:
                    break
                other = min(free, key=lambda x: abs(x.times()[1] - r.times()[1]))
                if max(r.times()[0], other.times()[0]) >= min(
                    r.times()[2], other.times()[2]
                ):
                    continue
                free.remove(other)
                yield i, other.times()[1] - r.times()[1]

        example = list(
            lags([[Rep.load(e) for e in group] for group in reference["people"]])
        )
        if example:
            target = float(np.median([v for _, v in example]))
            for i, delta in lags(reps):
                sync.append(
                    dict(
                        at=reps[0][i].times()[1],
                        delta=delta,
                        target=target,
                        issue=abs(delta - target) > 0.15,
                    )
                )
    return dict(people=result, sync=sync)
