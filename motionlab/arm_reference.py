"""Аналитическое плоское задание. Нет зависимости от MuJoCo и трекера."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Trial:
    name: str
    amplitude: tuple
    hz: tuple
    noise_px: float = 0
    dropout: bool = False


def elbow(hz, amplitude):
    return Trial(f"elbow-{hz:g}", (0.0, amplitude, 0.0), (0.0, hz, 0.0))


DEVELOPMENT = tuple(elbow(f, 1.0) for f in (0.5, 1.0, 2.0, 3.0))
JOINTS = ((0.45, 0.65, 0.3), (0.5, 1.25, 1.75))
CONTROL = (
    *(elbow(f, 0.8) for f in (0.75, 1.5, 2.5)),
    Trial("combined", *JOINTS),
    Trial("noise", *JOINTS, noise_px=1.0),
    Trial("gap", *JOINTS, dropout=True),
)
L = np.array([0.31, 0.26, 0.12])


def analytic(trial, t):
    """Относительные углы, затем три локальных IMU в порядке от плеча."""
    w = 2 * np.pi * np.array(trial.hz)
    phase = np.outer(t, w)
    q = np.sin(phase) * trial.amplitude
    theta = q.cumsum(axis=1)
    rate = (np.cos(phase) * w * trial.amplitude).cumsum(axis=1)
    alpha = (-q * w * w).cumsum(axis=1)
    sin, cos = np.sin(theta), np.cos(theta)
    # Рычаг l(sin θ, −cos θ) в мировой плоскости XZ.
    ax = L * (alpha * cos - rate**2 * sin)
    az = L * (alpha * sin + rate**2 * cos)
    # Смещение IMU равно 80% текущего звена, предыдущие звенья целиком.
    fx = ax.cumsum(axis=1) - 0.2 * ax
    fz = az.cumsum(axis=1) - 0.2 * az + 9.81
    imu = np.zeros((len(t), 3, 6))
    imu[:, :, 0] = cos * fx + sin * fz
    imu[:, :, 2] = -sin * fx + cos * fz
    imu[:, :, 4] = -rate
    return np.column_stack([q, imu.reshape(len(t), 18)])


def images(trial, fps=30):
    """Ортографические координаты в пикселях при 500 пикс/м."""
    rng = np.random.default_rng(314159)
    ids = (12, 14, 16, 20)
    for k in range(6 * fps + 1):
        t = k / fps
        phi = 0.0
        p = np.zeros((33, 4))
        p[[12, 14, 16, 20], 3] = 0.99
        p[12, :2] = [640, 150]
        for j, (a, f) in enumerate(zip(trial.amplitude, trial.hz, strict=True)):
            phi += a * np.sin(2 * np.pi * f * t)
            offset = 500 * L[j] * np.array([np.sin(phi), np.cos(phi)])
            p[ids[j + 1], :2] = p[ids[j], :2] + offset
        if trial.noise_px:
            p[[12, 14, 16, 20], :2] += rng.normal(0, trial.noise_px, (4, 2))
        if trial.dropout and 3 <= t < 3.3:
            p[[16, 20], 3] = 0.0
        yield t, p
