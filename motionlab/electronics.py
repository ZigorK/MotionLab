"""Два альтернативных преобразователя. Вход — массив на частоте физики."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Profile:
    fs: int = 200
    bits: int = 16
    span: tuple = (39.24, 8.72664626)
    bias: tuple = (0.18, -0.12, 0.09, 0.014, -0.021, 0.009)
    noise: tuple = (0.035, 0.004)
    drift: tuple = (0.001, 0.0002)
    gain: tuple = (1.03, 0.98, 1.012, 0.975, 1.016, 1.02)
    cross: tuple = ((0, 0.008, 0), (0.004, 0, 0.005), (0, -0.006, 0))
    tilt: tuple = (0.01, 0, -0.006)
    bandwidth: float = 80
    delay_ms: int = 1
    analog: bool = False
    vref: float = 3.3
    zero: float = 1.65
    volts_per_unit: tuple = (0.04, 0.18)
    ideal: bool = False
    lsm6dsox: bool = False

    @property
    def physics_hz(self):
        return 1040 if self.fs == 208 else 1000


def rc(x, fs, cut):
    if not 0 < cut < fs / 2:
        raise ValueError("Полоса вне диапазона")
    a = np.exp(-2 * np.pi * cut / fs)
    return lfilter([1 - a], [1, -a], x, axis=0, zi=a * x[:1])[0]


def adc(v, bits, vref):
    if not 2 <= bits <= 24 or vref <= 0:
        raise ValueError("АЦП")
    hi = 2**bits - 1
    code = np.rint(np.clip(v / vref, 0, 1) * hi).astype(np.int32)
    return code, code * vref / hi


def dac(code, bits, vref, fs, cut, upsample=20):
    y = np.repeat(np.asarray(code) * vref / (2**bits - 1), upsample, axis=0)
    return y, rc(y, fs * upsample, cut)


def registers(row):
    if np.any(np.abs(np.asarray(row, dtype=float) + 0.5) > 32767.5):
        raise ValueError("int16")
    return dict(enumerate(np.asarray(row, dtype="<i2").tobytes(), 0x20))


def lsm_registers(row):
    gyro_first = np.r_[row[3:], row[:3]]
    return {k + 2: v for k, v in registers(gyro_first).items()}


class Stream:
    """Состояние АЦП, дрейфа, RC и линии задержки между блоками."""

    def __init__(self, p, seed):
        self.p = p
        a, b = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(a)
        self.noise = np.random.default_rng(b)
        self.count = 0
        self.drift = np.zeros(6)
        self.prev = None
        self.tail = np.empty((0, 6))

    def apply(self, x):
        if not len(x):
            raise ValueError("Пустой блок")
        result = measure(x, self.p, self.rng, state=self)
        self.count += len(x)
        return result


def measure(x, p, rng, hz=None, state=None):
    hz = hz or p.physics_hz
    if p.lsm6dsox and (p.fs != 208 or p.analog or p.bits != 16 or p.ideal):
        raise ValueError("LSM6DSOX требует цифровой режим 16 бит, 208 Гц")
    if p.fs <= 0 or hz % p.fs or not 2 <= p.bits <= 24 or p.delay_ms < 0:
        raise ValueError("Частота должна делить частоту физики, разрядность 2…24")
    offset = state.count if state else 0
    idx = np.arange((-offset) % (hz // p.fs), len(x), hz // p.fs)
    if p.ideal:
        return dict(index=idx, raw=x[idx].copy())
    expand = lambda v: np.repeat(v, 3)
    span = expand((4 * 9.80665, np.deg2rad(500)) if p.lsm6dsox else p.span)
    if min(span) <= 0:
        raise ValueError("Диапазон")
    rot = Rotation.from_rotvec(p.tilt).as_matrix()
    y = (x.reshape(-1, 3) @ rot @ (np.eye(3) + p.cross).T).reshape(
        -1, 6
    ) * p.gain + p.bias
    drift = rng.normal(size=y.shape) * expand(p.drift) / np.sqrt(hz)
    if state:
        drift[0] += state.drift
    drift = np.cumsum(drift, axis=0)
    if state:
        state.drift = drift[-1].copy()
    y += drift
    y += (state.noise if state else rng).normal(size=y.shape) * expand(p.noise)
    lag = round(p.delay_ms * hz / 1000)
    idx = idx[idx + offset >= lag]
    if not len(idx) and not state:
        raise ValueError("Задержка больше записи")
    clipped = abs(y) > span
    lim = np.clip(y, -span, span)
    if p.analog:
        s = expand(p.volts_per_unit)
        if min(s) <= 0:
            raise ValueError("Чувствительность")
        volts = p.zero + s * lim
        clipped |= (volts < 0) | (volts > p.vref)
        lim = np.clip(volts, 0, p.vref)
    if state:
        if not 0 < p.bandwidth < hz / 2:
            raise ValueError("Полоса вне диапазона")
        alpha = np.exp(-2 * np.pi * p.bandwidth / hz)
        v, state.prev = lfilter(
            [1 - alpha],
            [1, -alpha],
            lim,
            axis=0,
            zi=state.prev if state.prev is not None else alpha * lim[:1],
        )
        history = np.vstack((state.tail, v))
        sampled = history[idx + len(state.tail) - lag]
        if lag:
            state.tail = history[-lag:].copy()
    else:
        v = rc(lim, hz, p.bandwidth)
        sampled = v[idx - lag]
    out = dict(index=idx)
    if state is not None:
        state.clipped = clipped
    if p.analog:
        code, back = adc(sampled, p.bits, p.vref)
        out.update(
            voltage=v, quant_V=back - sampled, raw=(back - p.zero) / s, code=code
        )
    else:
        z = sampled
        scale = 2 ** (p.bits - 1)
        lsb = (
            expand((0.000122 * 9.80665, np.deg2rad(0.0175)))
            if p.lsm6dsox
            else span / scale
        )
        code = np.clip(np.rint(z / lsb), -scale, scale - 1).astype(np.int32)
        out.update(raw=code * lsb, code=code)
    return out
