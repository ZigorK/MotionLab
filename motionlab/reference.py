"""Независимые решения для стенда с осями датчика вдоль тела."""

import numpy as np
from scipy.integrate import solve_ivp


def reference(
    t, mode, freq, amplitude, speed, force, pos, axis=(0, 0, 1), quat=(1, 0, 0, 0)
):
    r = np.zeros((len(t), 6))
    r[:, 2] = 9.81
    w = 2 * np.pi * freq
    if mode == "spring":
        r[:, 0] = -amplitude * w**2 * np.sin(t * w)
    elif mode == "linear":
        r[:, 0] = force
    elif mode == "spin":
        u = np.asarray(axis) / np.linalg.norm(axis)
        omega = speed * u
        r[:, 3:] = omega
        # Обратный поворот по Родригу и ускорение точки
        g = np.array([0.0, 0.0, 9.81])
        phi = speed * t[:, None]
        r[:, :3] = (
            g * np.cos(phi)
            - np.cross(u, g) * np.sin(phi)
            + u * (u @ g) * (1 - np.cos(phi))
            + np.cross(omega, np.cross(omega, pos))
        )
    elif mode == "pendulum":
        c = 9.81 * 0.5 / (0.25 + 0.4 * 0.04**2)
        q, v = solve_ivp(
            lambda t, x: [x[1], -c * np.sin(x[0])],
            (0, t[-1]),
            [amplitude, 0.0],
            t_eval=t,
            rtol=1e-10,
            atol=1e-12,
        ).y
        a = -c * np.sin(q)
        x, _, z = pos
        r[:, 0] = a * z - x * v**2 - 9.81 * np.sin(q)
        r[:, 2] = -a * x - z * v**2 + 9.81 * np.cos(q)
        r[:, 4] = v
    elif mode != "rest":
        raise ValueError(mode)
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
    return (r.reshape(-1, 3) @ rotation).reshape(-1, 6)
