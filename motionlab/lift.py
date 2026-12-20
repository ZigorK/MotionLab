"""Проверка задания на подъём прямой правой руки в плоскости кадра.

Здесь анализируются проекции по ключевым точкам, без состояния модели,
подавления шума в контроллере и подстановки пропущенных положений.
"""

import numpy as np

# Заданы до новой съёмки. Один интервал на попытку, время в секундах.
PHASES = (
    ("start", 0.0, 1.5, 0.20),
    ("raised", 1.5, 5.5, 0.40),
    ("return", 5.5, 8.0, 0.30),
)
MAX_GAP = 0.12
MIN_COVERAGE = 0.8


def projection(row):
    """Углы плеча от вертикали вниз и сгибания локтя. Справа для человека анфас."""
    if row.get("points") is None or row.get("target") is None:
        return None
    return projected_angles(np.asarray(row["points"])[[12, 14, 16], :2])


def projected_angles(xy):
    """Проекция по точкам плеча, локтя и запястья в пикселях."""
    arm, forearm = np.diff(xy, axis=0)
    if (
        not np.isfinite(xy).all()
        or min(np.linalg.norm(arm), np.linalg.norm(forearm)) < 4
    ):
        return None
    shoulder = np.degrees(np.arctan2(-arm[0], arm[1]))
    elbow = np.degrees(
        np.arctan2(abs(arm[0] * forearm[1] - arm[1] * forearm[0]), arm @ forearm)
    )
    return float(shoulder), float(elbow)


def longest_hold(times, mask):
    best = 0.0
    start = prev = None
    for t, ok in zip(times, mask, strict=True):
        if not ok:
            start = prev = None
            continue
        if prev is None or t - prev > MAX_GAP:
            start = t
        best = max(best, t - start)
        prev = t
    return float(best)


def evaluate_cycle(rows, start):
    """Временные окна привязаны к командам GUI. Пропуски прерывают удержание."""
    ts = np.array([v["received"] - start for v in rows])
    if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError("Нарушена хронология эксперимента")
    if len(ts) and (ts[0] < 0 or ts[-1] >= 8):
        raise ValueError("Кадры за пределами попытки")
    q = [projection(v) for v in rows]
    valid = np.array([a is not None for a in q], dtype=bool)
    warnings = np.array([bool(v.get("projection_warning")) for v in rows], dtype=bool)
    ang = np.array([a if a is not None else (np.nan, np.nan) for a in q]).reshape(-1, 2)
    shoulder, elbow = ang.T
    down = abs(shoulder) <= 30
    high = (shoulder >= 70) & (shoulder <= 110)
    straight = elbow <= 25
    usable = valid & ~warnings
    phases = {}
    for name, lo, hi, hold in PHASES:
        segment = (ts >= lo) & (ts < hi)
        obs = segment & usable
        pose = high if name == "raised" else down
        observed = ts[obs]
        # Доля времени по парам соседних пригодных кадров без мостов через пропуски.
        dt = np.diff(ts)
        connected = obs[:-1] & obs[1:] & (dt <= MAX_GAP)
        coverage = float(dt[connected].sum() / (hi - lo))
        duration = longest_hold(ts, obs & pose & straight)
        phases[name] = dict(
            observations=len(observed),
            coverage=coverage,
            pose_s=longest_hold(ts, obs & pose),
            straight_pose_s=duration,
            confirmed=duration + 1e-8 >= hold,
        )
    missing = [k for k, p in phases.items() if not p["confirmed"]]
    if any(p["coverage"] < MIN_COVERAGE for p in phases.values()):
        status = "insufficient"
    elif missing:
        status = "unconfirmed"
    else:
        status = "confirmed"
    return dict(
        status=status,
        missing=missing,
        phases=phases,
        frames=len(rows),
        tracked=int(valid.sum()),
        warnings=int(warnings.sum()),
        shoulder_p95_deg=float(np.percentile(shoulder[usable], 95))
        if usable.any()
        else None,
    )


class PoseCheck:
    """Пробная поза для выбора места перед съёмкой. Не входит в оценку."""

    def __init__(self):
        self.raised = False
        self.ready = False
        self.feedback = "Встань лицом к камере"
        self.last = self.since = None

    def observe(self, row):
        if self.ready:
            return
        t = row["received"]
        if self.last is None or not 0 < t - self.last <= MAX_GAP:
            self.since = None
        self.last = t
        q = projection(row)
        if q is None or row.get("projection_warning"):
            self.since = None
            self.feedback = (
                row.get("missing_reason")
                or row.get("projection_warning")
                or "Проверь, что рука видна"
            )
            return
        shoulder, elbow = q
        if elbow > 25:
            self.feedback = "Выпрями локоть"
        elif not self.raised and not 70 <= shoulder <= 110:
            self.feedback = "Правая рука в сторону, как на рисунке"
        elif self.raised and abs(shoulder) > 30:
            self.feedback = "Опусти прямую руку вдоль тела"
        else:
            self.feedback = "Хорошо видно • удерживай"
            if self.since is None:
                self.since = t
            if t - self.since >= (0.30 if self.raised else 0.40):
                self.ready = self.raised
                self.raised = True
                self.since = None
            return
        self.since = None
