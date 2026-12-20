"""Оценивание только по парам (условие опыта, серия измерений)."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .electronics import measure
from .physics import Mount, bench
from .sensors import record


def fit(known, observed):
    design = np.column_stack((known, np.ones(len(known))))
    a, _, rank, _ = np.linalg.lstsq(design, observed, rcond=None)
    if rank != 4 or np.linalg.cond(a[:3]) > 100:
        raise ValueError("Недостаточно независимых данных")
    return a.tolist()


def correct(raw, coeff):
    out = []
    for i, c in enumerate(coeff):
        a = np.array(c)
        out.append((raw[:, 3 * i : 3 * i + 3] - a[3]) @ np.linalg.inv(a[:3]))
    return np.column_stack(out)


def save(path, c):
    Path(path).write_text(json.dumps(c, indent=2))


def load(path):
    c = json.loads(Path(path).read_text())
    if np.shape(c) != (2, 4, 3) or not np.isfinite(c).all():
        raise ValueError("Формат калибровки")
    return c


def static(direction):
    r, _ = Rotation.align_vectors(
        np.array([0.0, 0.0, 1.0]), np.asarray(direction, dtype=float)
    )
    return bench("rest", mounts=[Mount(quat=tuple(np.roll(r.as_quat(), 1)))])


def series(e, p, rng):
    e.m.opt.timestep = 1 / p.physics_hz
    settle = max(0.3, 2 / p.bandwidth + p.delay_ms / 1000)
    t, x = record(e, settle + 0.7)
    a = measure(x, p, rng)
    y = a["raw"][t[a["index"]] >= settle]
    if len(y) < 8:
        raise ValueError("Мало измерений")
    return y


def collect(p, rng, speed=2.0):
    for axis in np.vstack([np.eye(3), -np.eye(3)]):
        yield (
            axis * 9.81,
            series(static(axis), p, rng),
            series(bench("spin", axis=axis, speed=speed), p, rng),
            axis * speed,
        )


def calibrate(p, rng, speed=2.0):
    return solve(list(collect(p, rng, speed)))


def solve(rows):
    a, rest, spin, w = zip(*rows)
    zero = np.vstack(rest)[:, 3:].mean(axis=0)
    rates = np.array([v[:, 3:].mean(axis=0) for v in spin])
    gyro = fit(w, rates - zero)
    gyro[3] = zero.tolist()
    return [fit(a, [v[:, :3].mean(axis=0) for v in rest]), gyro]


def verify(p, coeff, seed):
    """Серии, не участвовавшие в МНК. Метрики по осям в СИ."""
    rng = np.random.default_rng([seed, 81])
    axis = np.array([2.0, -1.0, 2.0]) / 3
    report = {}
    for label, e, sl, target in [
        ("acc", static(axis), slice(3), axis * 9.81),
        ("gyro", bench("spin", axis=axis, speed=1.3), slice(3, None), axis * 1.3),
    ]:
        raw = series(e, p, rng)
        corrected = correct(raw, coeff)
        result = {"target": target.tolist()}
        for name, signal in [("before", raw), ("after", corrected)]:
            v = signal[:, sl]
            result[name] = {
                "mean": v.mean(0).tolist(),
                "mae": abs(v - target).mean(0).tolist(),
                "rmse": np.sqrt(((v - target) ** 2).mean(0)).tolist(),
            }
        result["improvement_percent"] = [
            100 * (1 - y / x) if x > 1e-12 else None
            for x, y in zip(result["before"]["rmse"], result["after"]["rmse"])
        ]
        report[label] = result
    return report
