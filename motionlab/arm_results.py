"""Итог движения. Вход — только файлы опыта, без зависимостей от GUI."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .arm import LIMITS, PARTS
from .experiments import AXES
from .retarget import joint_targets

# Масштабы задаются до старта, независимо от амплитуд полученной записи.
PROTOCOL = dict(
    angle_deg=90.0,
    accel=9.81,
    gyro=float(np.pi / 2),
    angle_tol_deg=1.0,
    accel_tol=0.1,
    gyro_tol=0.01,
)
JOINTS = ("Плечо", "Локоть", "Запястье")
SEGMENTS = ("Плечо", "Предплечье", "Кисть")
STAGES = {"raw": "Исходный", "calibrated": "Калибровка", "filtered": "Фильтр"}
EXTERNAL = "Внешняя валидация не выполнена"


@dataclass
class Results:
    root: Path
    settings: dict
    frames: dict
    signals: dict
    report: dict


def indicators(diff, reference, scale, tolerance):
    if not len(diff):
        return {}
    rmse = float(np.sqrt(np.mean(diff**2)))
    maximum = float(np.max(abs(diff)))
    m = dict(
        mae=float(np.mean(abs(diff))),
        rmse=rmse,
        maximum=maximum,
        scale=scale,
        tolerance=tolerance,
        accuracy=None,
        nrmse=None,
        passed=None,
    )
    if len(diff) < 4:
        return m
    if np.ptp(reference) <= tolerance:
        m.update(passed=maximum <= tolerance)
    else:
        n = rmse / scale
        m.update(nrmse=n, accuracy=max(0.0, 100.0 * (1.0 - n)), passed=n <= 0.1)
    return m


def delay_ms(t, target, actual):
    """Оценка лага скорости. Требуем непрерывность и согласие половин записи."""
    if len(t) < 60 or not np.isfinite(target).all() or t[-1] - t[0] < 2:
        return None
    dt = np.median(np.diff(t))
    if (
        dt <= 0
        or np.max(np.diff(t)) > 1.55 * dt
        or np.max(abs(np.diff(target))) >= np.pi
    ):
        return None
    grid = np.arange(t[0], t[-1], dt)
    x, y = [np.diff(np.interp(grid, t, np.unwrap(q))) for q in (target, actual)]
    bound = min(round(0.4 / dt), len(x) // 8)
    if bound < 2:
        return None
    shifts = []
    for a, b in [(x, y), *zip(np.array_split(x, 2), np.array_split(y, 2), strict=True)]:
        u = a[bound:-bound]
        v = np.lib.stride_tricks.sliding_window_view(b, len(u))
        u = u - u.mean()
        v = v - v.mean(axis=1, keepdims=True)
        if np.std(u) < 1e-5:
            return None
        corr = (v @ u) / np.maximum(
            np.linalg.norm(v, axis=1) * np.linalg.norm(u), 1e-15
        )
        k = int(np.argmax(corr))
        if k < bound or k == 2 * bound or corr[k] < 0.8:
            return None
        if np.any(
            (abs(np.arange(len(corr)) - k) > max(1, round(0.08 / dt)))
            & (corr > corr[k] - 0.025)
        ):
            return None
        shifts.append(k - bound)
    if max(shifts) - min(shifts) > 1:
        return None
    return float(shifts[0] * dt * 1000)


def read_csv(path, columns):
    with path.open() as stream:
        if next(csv.reader(stream), []) != ["time_s", *columns]:
            raise ValueError(f"{path.name} • неверные столбцы")
        if not stream.readline().strip():
            raise ValueError(f"{path.name} • нет отсчётов")
    data = np.loadtxt(path, skiprows=1, delimiter=",", ndmin=2)
    if not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"{path.name} • неверные метки или значения")
    return data


def keys(labels):
    return [label + "_" + axis for label in labels for axis in AXES]


def same_time(a, b):
    return len(a) == len(b) and np.allclose(a, b, rtol=0, atol=1e-8)


def sensor(root, part, ideal, profile, proto, warnings):
    data = read_csv(root / (part + ".csv"), keys(STAGES))
    t = data[:, 0]
    series = {
        "time": t,
        **{k: data[:, 1 + i * 6 : 7 + i * 6] for i, k in enumerate(STAGES)},
    }
    fs = profile["fs"]
    regular = same_time(t, t[0] + np.arange(len(t)) / fs)
    if not regular:
        warnings.append(f"{part} • разрыв сетки IMU, спектр отключён")
    summary = dict(samples=len(t), regular=regular, metrics={})
    if ideal is not None:
        j = PARTS.index(part)
        it = ideal[:, 0]
        full = ideal[:, 1 + j * 6 : 7 + j * 6]
        series.update(ideal_time=it, ideal=full)
        if t[0] < it[0] - 1e-9 or t[-1] > it[-1] + 1e-9:
            warnings.append(f"{part} • IMU за пределами эталона, сравнение отключено")
        else:
            # При 208 Гц тот же линейный переход с 1000 Гц, что перед АЦП.
            ref = np.column_stack([np.interp(t, it, col) for col in full.T])
            series["reference"] = ref
            for stage in STAGES:
                summary["metrics"][stage] = {}
                for i, axis in enumerate(AXES):
                    key = "accel" if i < 3 else "gyro"
                    summary["metrics"][stage][axis] = indicators(
                        series[stage][:, i] - ref[:, i],
                        ref[:, i],
                        proto[key],
                        proto[key + "_tol"],
                    )
    if not profile["ideal"]:
        analog = profile["analog"]
        path = root / (part + "_adc.csv")
        if path.exists():
            try:
                adc = read_csv(path, keys(["code", "quant_V"] if analog else ["code"]))
                if not same_time(t, adc[:, 0]):
                    raise ValueError("Разные метки АЦП и IMU")
                series["code"] = adc[:, 1:7]
                if analog:
                    series["quant_V"] = adc[:, 7:]
            except ValueError as exc:
                warnings.append(str(exc))
        if analog and (root / (part + "_voltage.csv")).exists():
            try:
                v = read_csv(root / (part + "_voltage.csv"), keys(["V"]))
                series.update(voltage=v[:, 1:], voltage_time=v[:, 0])
            except ValueError as exc:
                warnings.append(str(exc))
    return series, summary


def analyze(root):
    root = Path(root)
    settings = json.loads((root / "settings.json").read_text())
    if settings.get("preview"):
        raise ValueError("Предпросмотр без позы • движения и IMU не записывались")
    proto = settings.get("analysis_protocol", PROTOCOL)
    profile = settings["config"]["profile"]
    with (root / "frames.jsonl").open() as stream:
        frames = []
        for row in map(json.loads, stream):
            row.pop("points", None)
            frames.append(row)
    if not frames:
        raise ValueError("Нет обработанных кадров")
    t = np.array([f["sim_s"] for f in frames], float)
    if not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("Нарушена шкала времени физики")
    targets = np.array([joint_targets(f) for f in frames])
    actual = np.array([f["actual"] for f in frames], float)
    error = actual - targets  # Ограниченные шарниры не вращаются сквозь упор.
    if not np.isfinite(actual).all() or np.isinf(targets).any():
        raise ValueError("Ошибка координат")
    tip = np.asarray([f.get("tip_error") for f in frames], float) * 100
    tip[~np.isfinite(targets).all(1)] = np.nan
    kinetic = settings["kin"]
    series = dict(
        time=t,
        target=np.degrees(targets),
        actual=np.degrees(actual),
        error=np.degrees(error),
        tip=tip,
    )
    for k in ("drive", "torque", "velocity"):
        series[k] = np.asarray(
            [f.get(k) if f.get(k) is not None else [None] * 3 for f in frames], float
        )
    joints = []
    for i in range(3):
        q = series["target"][:, i]
        good = np.isfinite(q)
        n = int(good.sum())
        m = indicators(
            series["error"][good, i],
            q[good],
            proto["angle_deg"],
            proto["angle_tol_deg"],
        )
        if kinetic:
            m.update(accuracy=None, nrmse=None, passed=None)
        joints.append(
            dict(
                tracked=n,
                range_deg=float(np.ptp(q[good])) if n else None,
                coverage=100 * n / len(t),
                lag_ms=None if kinetic else delay_ms(t, targets[:, i], actual[:, i]),
                metrics=m,
            )
        )
    valid = tip[np.isfinite(tip)]
    source = settings["source"]
    kind = (
        "Сценарий"
        if source == "exercise"
        else "Траектория"
        if source.endswith(".jsonl")
        else "Камера"
        if (root / "camera.json").exists()
        and (source.startswith("/dev/") or "scrcpy" in source.lower())
        else "Видео"
    )
    report = dict(
        run=root.name,
        source=kind,
        control="kinematic" if kinetic else settings.get("control", "position"),
        duration_s=float(t[-1] - t[0]),
        frames=len(t),
        joints=joints,
        tip_frames=len(valid),
        tip_cm=dict(
            rmse=float(np.sqrt(np.mean(valid**2))),
            mae=float(valid.mean()),
            maximum=float(valid.max()),
        )
        if len(valid)
        else {},
        protocol=proto,
        retrospective="analysis_protocol" not in settings,
        fs=profile["fs"],
        imu={},
        warnings=[],
        external=EXTERNAL,
    )
    if kind in ("Камера", "Видео") and len(t) > 1:
        duration = frames[-1]["time"] - frames[0]["time"]
        if duration > 0:
            report["fps"] = (len(t) - 1) / duration
    signals = {}
    ideal = None
    warnings = report["warnings"]
    if not kinetic:
        try:
            ideal = read_csv(root / "ideal.csv", keys(PARTS))
            if not same_time(ideal[:, 0], np.arange(len(ideal)) / 1000):
                raise ValueError("Разрыв сетки MuJoCo • сравнение IMU отключено")
        except (OSError, ValueError) as exc:
            ideal = None
            warnings.append(str(exc))
        for part in PARTS:
            try:
                signals[part], report["imu"][part] = sensor(
                    root, part, ideal, profile, proto, warnings
                )
            except (OSError, ValueError) as exc:
                warnings.append(str(exc))
    if (root / "clipping.json").exists():
        report["clipping"] = json.loads((root / "clipping.json").read_text())
    if list(root.glob("paired-*.json")):
        report["external_note"] = (
            "Есть отдельная проба Phyphox с гироскопом. Откройте «Сравнение с телефоном»."
        )
    elif settings.get("phyphox_run"):
        report["external_note"] = (
            "Приём Phyphox отмечен в настройках. Синхронизация и монтаж не подтверждены."
        )
    report["diagnostics"] = diagnose(frames, series, ideal, profile)
    return Results(root, settings, series, signals, report)


def diagnose(frames, series, ideal, profile):
    t = series["time"]
    q = series["target"]
    good = np.isfinite(q)
    dt = np.diff(t)
    gap = np.r_[False, dt > 1.8 * np.median(dt)] if len(dt) else np.array([False])
    back = np.vstack((np.zeros((1, 3), bool), good[1:] & ~good[:-1]))
    delta = np.diff(q, axis=0, prepend=q[:1])
    branch = abs(delta) > 180
    jumps = abs(delta) > 30
    drive = np.degrees(series["drive"])
    step = np.diff(drive, axis=0, prepend=drive[:1])
    limits = (abs(q) >= np.degrees(LIMITS) - 1e-4) | (
        abs(series["actual"]) >= np.degrees(LIMITS)
    )
    torque = abs(series["torque"]) >= np.array([65, 35, 8]) - 1e-5
    warning = [f.get("projection_warning") or "" for f in frames]
    missing = [f.get("missing_reason") or "" for f in frames]
    flags = [[] for _ in frames]
    for i in range(len(t)):
        if gap[i]:
            flags[i].append(f"Интервал {dt[i - 1] * 1000:.0f} мс")
        if warning[i]:
            flags[i].append(warning[i])
        if missing[i] and (i == 0 or missing[i] != missing[i - 1]):
            flags[i].append(missing[i])
        for j, name in enumerate(JOINTS):
            events = []
            if back[i, j]:
                events.append("цель восстановлена")
            if branch[i, j]:
                events.append("возможный переход ±π")
            if jumps[i, j]:
                events.append(f"скачок {delta[i, j]:+.1f}°")
            if abs(step[i, j]) > 30:
                events.append(f"команда {step[i, j]:+.1f}°")
            if limits[i, j] and (i == 0 or not limits[i - 1, j]):
                events.append("предел угла")
            if torque[i, j] and (i == 0 or not torque[i - 1, j]):
                events.append("предел момента")
            if events:
                flags[i].append(name + " • " + ", ".join(events))
    d = dict(
        gaps=int(gap.sum()),
        max_dt_ms=float(dt.max() * 1000) if len(dt) else None,
        projection=sum(bool(v) for v in warning),
        missing=sum(bool(v) for v in missing),
        restored=back.sum(0).tolist(),
        jumps=jumps.sum(0).tolist(),
        branch=branch.sum(0).tolist(),
        at_limit=limits.sum(0).tolist(),
        torque_limit=torque.sum(0).tolist(),
        peaks={},
    )
    if ideal is not None:
        for j, part in enumerate(PARTS):
            imu = ideal[:, 1 + 6 * j : 7 + 6 * j]
            norm = np.linalg.norm(imu[:, :3], axis=1)
            k = int(norm.argmax())
            it = ideal[:, 0]
            idx = int(
                np.clip(
                    np.searchsorted(t, it[k] + 1.0e-9, side="right") - 1, 0, len(t) - 1
                )
            )
            span = np.repeat(
                [4 * 9.80665, np.deg2rad(500)]
                if profile.get("lsm6dsox")
                else profile["span"],
                3,
            )
            peak = dict(
                norm=float(norm[k]),
                time_s=float(it[k]),
                frame=idx,
                from_command_ms=max(0.0, float((it[k] - t[idx]) * 1000)),
                beyond=(abs(imu) > span).sum(0).tolist()
                if not profile["ideal"]
                else None,
            )
            d["peaks"][part] = peak
            flags[idx].insert(
                0,
                f"{SEGMENTS[j]} • пик |f| {norm[k]:.1f} м/с² через {peak['from_command_ms']:.0f} мс",
            )
    d["events"] = [
        dict(frame=i, t=float(t[i]), text=" · ".join(f))
        for i, f in enumerate(flags)
        if f
    ]
    return d
