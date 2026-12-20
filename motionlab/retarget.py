"""Перенос точек в команды. Офлайн-траектория доступна только при явном выборе."""

from collections import deque
from statistics import median

import numpy as np

from .arm import LENGTHS, LIMITS, PARTS, arm
from .control import SmoothControl, TorqueControl
from .sensors import ideal


def wrap(q):
    return np.arctan2(np.sin(q), np.cos(q))


def angles(xy):
    v = np.diff(np.asarray(xy), axis=0)
    if np.min(np.linalg.norm(v, axis=1)) < 1e-6:
        raise ValueError("Нулевая длина")
    # x вправо, y вниз на изображении
    a = np.arctan2(v[:, 0], v[:, 1])
    return wrap(np.diff(a, prepend=0))


def endpoints(q, lengths=LENGTHS):
    a = np.cumsum(q)
    return np.cumsum(
        np.column_stack([np.sin(a), -np.cos(a)]) * np.array(lengths)[:, None], axis=0
    )


class PlanarCheck:
    """Каузальная проверка двух жёстких звеньев при неподвижной камере."""

    def __init__(self):
        self.history = [deque(maxlen=32), deque(maxlen=32)]

    def check(self, t, pixels, visible):
        rejected = []
        for j, history in enumerate(self.history):
            if not visible[j]:
                continue
            while history and t - history[0][0] > 0.25:
                history.popleft()
            if history and t <= history[-1][0]:
                raise ValueError("Время кадра")
            if len(history) >= 3:
                reference = median(x for _, x in history)
                if not 0.75 <= pixels[j] / reference <= 4 / 3:
                    rejected.append(j)
            # Устойчивое изменение масштаба должно вытеснить старую медиану.
            history.append((t, pixels[j]))
        return rejected


class Tracker:
    def __init__(self, right=True, tau=0.035, lengths=LENGTHS, planar_check=False):
        self.geometry = PlanarCheck() if planar_check else None
        self.rejected = []
        self.ids = [12, 14, 16, 20] if right else [11, 13, 15, 19]
        self.last = np.full(3, -np.inf)
        self.raw = np.zeros(3)
        self.q = np.zeros(3)
        self.tau = tau
        self.lengths = np.asarray(lengths[:2], dtype=float)
        if self.lengths.shape != (2,) or np.any(self.lengths <= 0):
            raise ValueError("Проверьте длины сегментов")
        self.reason = None
        self.warning = None

    def update(self, p, size, t):
        """Совместимость с потребителями, которым нужны все три угла."""
        q = self.update_joints(p, size, t)
        return q if np.isfinite(q).all() else None

    def update_joints(self, p, size, t):
        """Только наблюдаемые углы. Пропуски NaN остаются вне приводов."""
        out = np.full(3, np.nan)
        self.rejected = []
        self.reason = None
        self.warning = None
        if p is None:
            self.reason = "Человек не обнаружен"
            return out
        a = np.asarray(p)[self.ids]
        bad = (
            ~np.isfinite(a).all(axis=1)
            | (a[:, 3] < 0.55)
            | (a[:, :2] < 0).any(axis=1)
            | (a[:, :2] >= size).any(axis=1)
        )
        if bad.any():
            names = ("плечо", "локоть", "запястье", "кисть")
            self.reason = "Плохо видно • " + ", ".join(
                name for name, lost in zip(names, bad, strict=True) if lost
            )
        segments = np.diff(a[:, :2], axis=0)
        pixels = np.linalg.norm(segments, axis=1)
        visible = ~(bad[:-1] | bad[1:])
        if (visible & (pixels < 4)).any() and not self.reason:
            self.reason = "Точки руки слишком близко"
        visible &= pixels >= 4
        if self.geometry:
            self.rejected = self.geometry.check(t, pixels, visible)
            if self.rejected:
                visible[self.rejected] = False
                names = ("плечо", "предплечье")
                self.warning = "Скачок длины проекции • " + ", ".join(
                    names[j] for j in self.rejected
                )
        # Каждый относительный угол требует обоих прилегающих звеньев.
        valid = visible & np.r_[True, visible[:-1]]
        headings = np.arctan2(segments[:, 0], segments[:, 1])
        q = wrap(np.diff(headings, prepend=0))
        if valid[1]:
            scales = pixels[:2] / self.lengths
            if min(scales) < 0.5 * max(scales):
                self.warning = "Сильное укорочение проекции • двигай рукой в сторону"
            if abs(q[1]) > LIMITS[1]:
                # У ограниченного шарнира нет пути через ±π. Две проекции
                # сложенной руки не должны давать команды на разные упоры.
                self.warning = "Проекция локтя за пределом модели"
                valid[1] = False
        for j in np.flatnonzero(valid):
            dt = t - self.last[j]
            if dt <= 0:
                raise ValueError("Время кадра")
            if dt < 0.25:
                if abs(q[j] - self.raw[j]) > 0.45 + 16 * dt:
                    self.reason = "Скачок угла • верни руку в плоскость кадра"
                    continue
                alpha = 1 - np.exp(-dt / self.tau) if self.tau else 1.0
                self.q[j] = wrap(self.q[j] + alpha * wrap(q[j] - self.q[j]))
            else:
                self.q[j] = q[j]
            self.raw[j] = q[j]
            self.last[j] = t
            out[j] = np.clip(self.q[j], -LIMITS[j], LIMITS[j])
        return out


def joint_targets(row):
    """Массив для расчёта или графика, включая старые полнокадровые записи."""
    values = row.get("joint_target", row.get("target"))
    return np.full(3, np.nan) if values is None else np.asarray(values, dtype=float)


class Replay:
    def __init__(
        self,
        kinematic=False,
        lengths=LENGTHS,
        mounts=None,
        *,
        control="position",
        plan=None,
        trace=None,
    ):
        if (
            control not in ("position", "predict", "offline", "smooth")
            or (control == "offline") != (plan is not None)
            or (kinematic and control != "position")
        ):
            raise ValueError("Несовместимый режим управления")
        self.e = arm(lengths, mounts, motors=control != "position")
        self.motor = None
        if control == "smooth":
            self.motor = SmoothControl(self.e)
        elif control != "position":
            self.motor = TorqueControl(self.e, plan)
        self.trace = trace
        self.lengths = lengths
        self.kinematic = kinematic
        self.tick = 0
        self.start = None
        self.last = None
        self.deadline = np.full(3, -1, dtype=int)

    def advance(self, t, q):
        if self.start is None:
            self.start = t
        if self.last is not None and t <= self.last:
            raise ValueError("Время должно возрастать")
        self.last = t
        end = round((t - self.start) * 1000)
        if end - self.tick > 3000:
            raise ValueError("Разрыв >3 с, начните новую запись")
        e = self.e
        samples = []
        q = np.full(3, np.nan) if q is None else np.asarray(q, dtype=float)
        if q.shape != (3,) or np.isinf(q).any():
            raise ValueError("Некорректная цель")
        observed = np.isfinite(q)
        complete = observed.all()
        if self.kinematic:
            e.d.qpos[observed] = q[observed]
            e.d.time = end * 0.001
            e.forward()
        else:
            while self.tick < end:
                if self.motor:
                    self.motor.apply(self.tick)
                    e.forward()
                else:
                    for j, deadline in enumerate(self.deadline):
                        if self.tick == deadline:
                            e.d.ctrl[j] = e.d.qpos[j]
                            e.forward()
                imu = np.concatenate(
                    [[self.tick * 0.001], *[ideal(e, b) for b in PARTS]]
                )
                samples.append(imu)
                if self.trace is not None:
                    self.trace(self.tick, e.d, imu)
                e.step()
                self.tick += 1
            if self.motor:
                self.motor.observe(end, q, t-self.start)
                drive = self.motor.apply(end)
                e.forward()
            else:
                e.d.ctrl[observed] = np.clip(q, -LIMITS, LIMITS)[observed]
                self.deadline[observed] = end + 250
                drive = e.d.ctrl.copy()
                if observed.any():
                    e.forward()
        self.tick = end
        actual = e.d.qpos.copy()
        tip = e.d.site("end2").xpos[[0, 2]].copy()
        return {
            "time": t,
            "sim_s": e.d.time,
            "target": q if complete else None,
            "joint_target": [
                float(x) if ok else None for x, ok in zip(q, observed, strict=True)
            ],
            "observed": observed.tolist(),
            "drive": None if self.kinematic else drive,
            "torque": None if self.kinematic else e.d.actuator_force.copy(),
            "joint_error": [
                float(wrap(x - y)) if ok else None
                for x, y, ok in zip(actual, q, observed, strict=True)
            ],
            "actual": actual,
            "velocity": e.d.qvel.copy(),
            "tip": tip,
            "angle_error": wrap(actual - q) if complete else None,
            "tip_error": None
            if not complete
            else float(np.linalg.norm(tip - endpoints(q, self.lengths)[-1])),
        }, samples
