"""Динамика руки с управлением моментом. Все величины в СИ."""

from collections import deque

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import firwin

from .arm import LIMITS


def offline_plan(times, angles):
    """Только для записей. Кубические сплайны независимы на участках без потерь."""
    t = np.asarray(times, float)
    a = np.asarray(angles, float)
    if (
        t.ndim != 1
        or len(t) < 2
        or a.shape != (len(t), 3)
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(t) > 3)
    ):
        raise ValueError("Нарушена хронология записи")
    t = t - t[0]
    ticks = np.rint(t * 1000).astype(int)
    if np.any(np.diff(ticks) <= 0):
        raise ValueError("Несколько целей на шаг физики")
    result = np.full((ticks[-1] + 1, 3, 3), np.nan)
    gap = min(0.12, 1.6 * np.median(np.diff(t)))
    for j in range(3):
        ix = np.flatnonzero(np.isfinite(a[:, j]))
        breaks = (
            (np.diff(ix) > 1)
            | (np.diff(t[ix]) > gap)
            | (abs(np.diff(a[ix, j])) > np.pi)
        )
        for seg in np.split(ix, np.flatnonzero(breaks) + 1):
            if not len(seg):
                continue
            if len(seg) == 1:
                result[ticks[seg[0]], :, j] = a[seg[0], j], 0, 0
                continue
            x, y = t[seg], a[seg, j]
            # ФНЧ применяется на равномерной сетке только внутри видимой серии.
            if len(seg) >= 16:
                grid = np.linspace(x[0], x[-1], len(x))
                rate = 1 / (grid[1] - grid[0])
                # Симметричное окно ограничивает влияние будущего скачка на покой.
                half = min(len(x) - 1, max(1, int(rate / 3 + 1.0e-6)))
                taps = firwin(
                    2 * half + 1, min(5.0, rate * 0.4), fs=rate, window="hamming"
                )
                uniform = CubicSpline(x, y, bc_type="natural")(grid)
                extended = np.pad(uniform, half, mode="reflect", reflect_type="odd")
                y = np.convolve(extended, taps, mode="valid")
                x = grid
            curve = CubicSpline(x, y, bc_type="natural")
            sl = slice(ticks[seg[0]], ticks[seg[-1]] + 1)
            u = np.clip(np.arange(sl.start, sl.stop) / 1000, x[0], x[-1])
            for order in range(3):
                result[sl, order, j] = curve(u, order)
    return result


class TorqueControl:
    """Обратная динамика и обратная связь. В потоке доступно только прошлое."""

    def __init__(self, engine, plan=None):
        self.engine = engine
        self.plan = plan
        self.bound = engine.m.actuator_forcerange[:, 1].copy()
        self.q = np.zeros(3)
        self.v = np.zeros(3)
        self.last = np.full(3, -1000, dtype=int)
        self.hold = np.zeros(3)
        self.scaled = False
        self.speed = 32.0

    def observe(self, tick, angles, stamp=None):
        measured = np.isfinite(angles)
        dt = (tick - self.last) * 0.001
        if self.plan is None:
            good = measured & (dt >= 0.005) & (dt <= 0.08)
            self.v[measured] = 0
            self.v[good] = np.clip((angles[good] - self.q[good]) / dt[good], -7.0, 7.0)
        self.last[measured] = tick
        self.q[measured] = angles[measured]
        self.hold[measured] = angles[measured]

    def desired(self, tick):
        age = tick - self.last
        freeze = age == 250
        self.hold[freeze] = self.engine.d.qpos[freeze]
        if self.plan is not None:
            q, v, a = self.plan[tick]
            valid = np.isfinite(q)
            self.hold[valid] = q[valid]
            return self.hold.copy(), np.where(valid, v, 0.0), np.where(valid, a, 0.0)
        # Прогноз не дольше 40 мс, затем прекращение движения уставки.
        active = age < 40
        q = self.q + np.minimum(age, 40) * 0.001 * self.v
        return (
            np.where(age >= 250, self.hold, q),
            np.where(active, self.v, 0.0),
            np.zeros(3),
        )

    def acceleration(self, tick, q, v, a):
        d = self.engine.d
        return a + 2 * self.speed * (v - d.qvel) + self.speed**2 * (q - d.qpos)

    def apply(self, tick):
        e = self.engine
        d = e.d
        q, v, a = self.desired(tick)
        beyond = abs(q) > LIMITS
        q = np.clip(q, -LIMITS, LIMITS)
        v = np.where(beyond, 0.0, np.clip(v, -20.0, 20.0))
        a = np.where(beyond, 0.0, np.clip(a, -400.0, 400.0))
        # Желаемое ускорение с критическим демпфированием по ошибке.
        u = self.acceleration(tick, q, v, a)
        inertia = np.empty(3)
        mj.mj_mulM(e.m, d, inertia, u)
        bias = d.qfrc_bias - d.qfrc_passive
        # Один множитель для связанной руки сохраняет направление ускорения.
        room = np.maximum(self.bound - np.sign(inertia) * bias, 1.0e-6)
        ratio = float(np.max(abs(inertia) / room))
        self.scaled = ratio > 1.0
        d.ctrl[:] = np.clip(bias + inertia / max(1.0, ratio), -self.bound, self.bound)
        return q


class SmoothControl(TorqueControl):
    """Потоковый привод. Ограничения относятся к заданию, а не к фактическому ускорению."""

    def __init__(self, engine):
        super().__init__(engine)
        self.speed = 21.0
        self.history = [deque(maxlen=4) for _ in range(3)]
        self.acc = np.zeros(3)
        self.out = np.zeros(3)
        self.applied = -1
        self.step = engine.m.opt.timestep

    def observe(self, tick, angles, stamp=None):
        stamp = tick * self.step if stamp is None else stamp
        for i, h in enumerate(self.history):
            if not np.isfinite(angles[i]):
                h.clear()
                continue
            if h:
                dt = stamp - h[-1][0]
                if not 0.005 <= dt <= 0.08 or abs(angles[i] - h[-1][1]) > 12 * dt:
                    h.clear()
            h.append((stamp, angles[i]))
            self.last[i] = tick
            self.q[i] = self.hold[i] = angles[i]
            self.acc[i] = self.v[i] = 0
            if len(h) < 3:
                continue
            t, x = np.array(h).T
            u = t - stamp
            # Аппроксимируются только уже принятые точки. Сохраняем исходную команду в журнале.
            degree = 2 if len(h) == h.maxlen else 1
            coeff = np.linalg.lstsq(
                np.vander(u, degree + 1, increasing=True), x, rcond=None
            )[0]
            self.q[i] = coeff[0]
            self.v[i] = np.clip(coeff[1], -8.0, 8.0)
            if degree == 2:
                self.acc[i] = np.clip(2 * coeff[2], -100.0, 100.0)

    def desired(self, tick):
        age = tick - self.last
        u = np.minimum(age * self.step, 0.04)
        active = age * self.step < 0.04
        q = self.q + u * (self.v + 0.5 * u * self.acc)
        v = np.where(active, self.v + u * self.acc, 0.0)
        a = np.where(active, self.acc, 0.0)
        return q, v, a

    def acceleration(self, tick, q, v, a):
        # На границе кадров apply вызывается дважды для одного шага.
        if tick != self.applied:
            d = self.engine.d
            velocity = np.clip(v + self.speed * 0.5 * (q - d.qpos), -8.0, 8.0)
            goal = np.clip(a + 2 * self.speed * (velocity - d.qvel), -140.0, 140.0)
            change = (goal - self.out) * (-np.expm1(-self.step / 0.014))
            self.out += np.clip(change, -6500.0 * self.step, 6500.0 * self.step)
            self.applied = tick
        return self.out
