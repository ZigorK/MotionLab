import numpy as np
from scipy.signal import correlate, correlation_lags

from .dsp import stats


def metrics(y, r, fs, scale, tolerance):
    if len(y) != len(r) or len(y) < 4 or scale <= 0 or not np.isfinite([y, r]).all():
        raise ValueError("Недостаточно данных")
    d = y - r
    rmse = float(np.sqrt(np.mean(d * d)))
    m = dict(
        mae=float(np.mean(abs(d))),
        rmse=rmse,
        maximum=float(max(abs(d))),
        correlation=None,
        accuracy=None,
    )
    if np.ptp(r) <= tolerance:
        m.update(tolerance=tolerance, passed=m["maximum"] <= tolerance)
    else:
        n = rmse / scale
        m.update(
            scale=float(scale),
            nrmse=float(n),
            accuracy=float(max(0, 100 * (1 - n))),
            passed=bool(n <= 0.1),
        )
        if np.ptp(y) > 1e-10:
            lag = correlation_lags(len(y), len(r))[
                np.argmax(correlate(y - y.mean(), r - r.mean()))
            ]
            m.update(
                correlation=float(np.corrcoef(y, r)[0, 1]),
                lag_s=float(lag / fs),
                amplitude_error=float((np.ptp(y) - np.ptp(r)) / 2),
                frequency_error=stats(y, fs)["frequency"] - stats(r, fs)["frequency"],
            )
    return m


def rotation_error(a, b):
    return np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))


def tracking(frames):
    """Старые показатели только по полным целям, joints по каждому суставу."""
    valid = [r for r in frames if r.get("angle_error") is not None]
    report = dict(frames=len(frames), tracked=len(valid))
    errors = [r.get("joint_error", r.get("angle_error")) for r in frames]
    joints = {}
    for i, name in enumerate(("shoulder", "elbow", "wrist")):
        values = np.asarray(
            [e[i] for e in errors if e is not None and e[i] is not None]
        )
        joints[name] = {
            "tracked": len(values),
            "rmse_rad": float(np.sqrt(np.mean(values**2))) if len(values) else None,
            "mae_rad": float(np.mean(abs(values))) if len(values) else None,
            "peak_rad": float(max(abs(values))) if len(values) else None,
        }
    report["joints"] = joints
    if not valid:
        return report
    err = np.array([r["angle_error"] for r in valid])
    tip = np.array([r["tip_error"] for r in valid])
    t = np.array([r["time"] for r in valid])
    lag = [None] * 3
    if (
        len(t) > 5
        and len(t) == len(frames)
        and np.allclose(np.diff(t), np.mean(np.diff(t)), rtol=0.02)
    ):
        a, b = [
            np.unwrap(np.array([r[k] for r in valid]), axis=0)
            for k in ("actual", "target")
        ]
        for i in range(3):
            if np.ptp(b[:, i]) > 0.05 and np.ptp(a[:, i]) > 0.05:
                x, y = np.gradient(a[:, i]), np.gradient(b[:, i])
                if min(x.std(), y.std()) > 1e-8:
                    shift = correlation_lags(len(x), len(y))[
                        np.argmax(correlate(x - x.mean(), y - y.mean()))
                    ]
                    lag[i] = float(shift * np.mean(np.diff(t)))
    return dict(
        **report,
        duration_s=float(t[-1] - t[0]),
        rmse_rad=np.mean(err**2, axis=0) ** 0.5,
        mae_rad=np.mean(abs(err), axis=0),
        peak_rad=np.max(abs(err), axis=0),
        tip_rmse_m=float(np.mean(tip**2) ** 0.5),
        lag_s=lag,
    )
