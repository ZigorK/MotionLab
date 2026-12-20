import numpy as np
from scipy import signal


class Filter:
    def __init__(self, fs, cut=25, order=2, kind="butter", window=9):
        if not 0 < cut < fs / 2 or window < 1 or order < 1:
            raise ValueError("Настройки фильтра")
        self.fs = fs
        self.sos = None
        if kind in ("butter", "cheby"):
            self.sos = signal.iirfilter(
                order,
                cut,
                fs=fs,
                btype="lowpass",
                ftype={"butter": "butter", "cheby": "cheby1"}[kind],
                rp=0.4,
                output="sos",
            )
        elif kind == "mean":
            self.b = np.ones(window) / window
        elif kind == "fir":
            self.b = signal.firwin(window, cut, fs=fs)
        else:
            raise ValueError(kind)
        self.state = None

    def apply(self, x, offline=False):
        if self.sos is not None:
            if offline:
                return signal.sosfiltfilt(self.sos, x, axis=0)
            if self.state is None:
                self.state = (
                    signal.sosfilt_zi(self.sos).reshape((-1, 2) + (1,) * (x.ndim - 1))
                    * x[0]
                )
            y, self.state = signal.sosfilt(self.sos, x, axis=0, zi=self.state)
        else:
            if len(self.b) == 1:
                return x.copy()
            if offline:
                return signal.filtfilt(self.b, [1], x, axis=0)
            if self.state is None:
                self.state = (
                    signal.lfilter_zi(self.b, [1]).reshape((-1,) + (1,) * (x.ndim - 1))
                    * x[0]
                )
            y, self.state = signal.lfilter(self.b, [1], x, axis=0, zi=self.state)
        return y


def spectrum(x, fs):
    n = len(x)
    w = signal.windows.hann(n, sym=False)
    y = np.abs(np.fft.rfft((x - np.mean(x)) * w)) * 2 / w.sum()
    if n % 2 == 0:
        y[-1] /= 2
    return np.fft.rfftfreq(n, 1 / fs), y


def stats(x, fs):
    f, a = spectrum(x, fs)
    return dict(
        mean=float(np.mean(x)),
        std=float(np.std(x)),
        rms=float(np.mean(x * x) ** 0.5),
        peak=float(np.max(abs(x))),
        frequency=float(f[1 + np.argmax(a[1:])]) if np.ptp(x) > 1e-10 else None,
    )


def orientation(samples, fs, tau=0.5):
    """Матрица датчик → мир. Коррекция наклона при |a| около g."""
    from scipy.spatial.transform import Rotation

    r = Rotation.identity()
    for a in samples:
        r = r * Rotation.from_rotvec(a[3:] / fs)
        norm = np.linalg.norm(a[:3])
        if abs(norm - 9.81) < 0.6:
            v = r.apply(a[:3] / norm)
            axis = np.cross(v, [0, 0, 1])
            r = Rotation.from_rotvec(axis * (1 - np.exp(-1 / (fs * tau)))) * r
        yield r.as_matrix()


def sampling(tone, fs, bits=8):
    from .electronics import adc

    t = np.arange(fs * 2) / fs
    x = np.sin(2 * np.pi * tone * t)
    code, v = adc(1 + x, bits, 2.0)
    return t, x, code, v - 1


def vqf_orientation(acc, gyr, fs):
    """Потоковый VQF с параметрами по умолчанию, без магнитометра, wxyz."""
    from vqf import VQF

    return VQF(1 / fs).updateBatch(
        np.ascontiguousarray(gyr, dtype=float), np.ascontiguousarray(acc, dtype=float)
    )["quat6D"]
