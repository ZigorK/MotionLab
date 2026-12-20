"""Внешний CSV t,x,y,z. Сдвиг задаётся по внешнему событию, не оптимизируется."""

import csv as csvfile
import json
from pathlib import Path

import numpy as np

from .arm import PARTS
from .experiments import AXES, reopen
from .validation import metrics


def read_xyz(path):
    """Таблица с заголовком и порядком время, X, Y, Z, [модуль]."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        first = stream.readline()
        sep = ";" if ";" in first else "\t" if "\t" in first else ","
        stream.seek(0)
        reader = csvfile.reader(stream, delimiter=sep)
        header = next(reader, [])
        if len(header) not in (4, 5):
            raise ValueError("Нужны t,x,y,z и необязательный модуль")
        rows = []
        for i, row in enumerate(reader, 2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Неполная строка {i}")
            rows.append([float(v.replace(",", ".")) for v in row[:4]])
    if len(rows) < 4 or not np.isfinite(rows).all():
        raise ValueError("Нужно минимум четыре конечных отсчёта")
    return np.array(rows)


def arm_channels(root, segment, stage):
    root = Path(root)
    settings = json.loads((root / "settings.json").read_text())
    if settings["kin"] or settings["preview"] or segment not in PARTS:
        raise ValueError("Нужна запись динамической руки")
    j = PARTS.index(segment)
    mounts = settings.get("mounts")
    pos, quat = (
        mounts[j] if mounts else ([0, 0, -0.8 * settings["lengths"][j]], [1, 0, 0, 0])
    )
    rows = np.genfromtxt(root / (segment + ".csv"), names=True, delimiter=",", ndmin=1)
    data = np.column_stack([rows[f"{stage}_{axis}"] for axis in AXES])
    return (
        rows["time_s"],
        {stage: data},
        {"mount": pos, "quat": quat, "config": settings["config"]},
    )


def sync(t, src, values, gap):
    if (
        not np.isfinite(gap)
        or gap <= 0
        or len(src) < 2
        or len(src) != len(values)
        or not np.isfinite(t).all()
        or not np.isfinite(src).all()
        or not np.all(np.diff(t) > 0)
        or not np.all(np.diff(src) > 0)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Разрыв или порядок данных")
    j = np.searchsorted(src, t).clip(1, len(src) - 1)
    valid = (
        (t >= src[0])
        & (t <= src[-1])
        & ((src[j] - src[j - 1] <= gap) | (src[j] == t) | (src[j - 1] == t))
    )
    if valid.sum() < 4:
        raise ValueError("Мало совпадающих меток")
    return valid, np.column_stack([np.interp(t[valid], src, a) for a in values.T])


def compare(
    root,
    csv,
    unit,
    offset,
    rotation,
    position,
    scale,
    maxgap=0.05,
    time_unit="s",
    stage="calibrated",
    segment=None,
):
    rotation = np.asarray(rotation, dtype=float)
    if (
        rotation.shape != (3, 3)
        or np.shape(position) != (3,)
        or not np.isfinite([offset, scale]).all()
        or scale <= 0
    ):
        raise ValueError("Проверьте масштаб, метку и параметры установки")
    t, d, r = reopen(root) if segment is None else arm_channels(root, segment, stage)
    fs = r["config"]["profile"]["fs"]
    if len(t) < 4 or not np.allclose(np.diff(t), 1 / fs, atol=1e-8, rtol=0):
        raise ValueError("Проверьте сетку времени модели")
    if not np.allclose(position, r["mount"], atol=0.001, rtol=0):
        raise ValueError("Положение IMU отличается более чем на 1 мм")
    if (
        not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or np.linalg.det(rotation) < 0
    ):
        raise ValueError("Ожидается поворот в систему модели")
    a = read_xyz(csv)
    ts = a[:, 0] * {"s": 1, "ms": 0.001, "ns": 1e-9}[time_unit] + offset
    vals = (
        a[:, 1:]
        @ rotation.T
        * {"g": 9.80665, "m/s2": 1, "deg/s": np.pi / 180, "rad/s": 1}[unit]
    )
    gyro = unit in ("deg/s", "rad/s")
    start = 3 if gyro else 0
    mask, x = sync(t, ts, vals, maxgap)
    y = d[stage][mask, start : start + 3]
    table = {}
    for i in range(3):
        m = metrics(y[:, i], x[:, i], fs, scale, 0.01 if gyro else 0.1)
        if not mask.all():
            for k in ("frequency_error", "lag_s"):
                m.pop(k, None)
        table[AXES[start + i]] = m
    return np.column_stack([t[mask], x, y, y - x]), {
        "file": str(csv),
        "run": str(root),
        "segment": segment,
        "source_verified": False,
        "mount_wxyz": r.get("quat", r["config"].get("quat")),
        "input_time_unit": time_unit,
        "scale_si": scale,
        "max_gap_s": maxgap,
        "samples": int(mask.sum()),
        "model_samples": len(t),
        "aligned_interval_s": [float(t[mask][0]), float(t[mask][-1])],
        "unit": unit,
        "offset_s": offset,
        "rotation": rotation.tolist(),
        "position": position,
        "stage": stage,
        "coverage": float(mask.mean()),
        "metrics": table,
    }


if __name__ == "__main__":
    import argparse

    from .session import folder

    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("csv")
    p.add_argument("unit", choices=["g", "m/s2", "deg/s", "rad/s"])
    p.add_argument("--time-unit", default="s", choices=["s", "ms", "ns"])
    p.add_argument("--offset", required=True, type=float)
    p.add_argument("--scale", required=True, type=float)
    p.add_argument("--position", required=True, type=float, nargs=3)
    p.add_argument("--rotation", type=float, nargs=9, default=np.eye(3).ravel())
    p.add_argument("--segment", choices=PARTS)
    p.add_argument(
        "--stage", choices=["raw", "calibrated", "filtered"], default="calibrated"
    )
    p.add_argument("--maxgap", type=float, default=0.05)
    args = p.parse_args()
    data, report = compare(
        args.run,
        args.csv,
        args.unit,
        args.offset,
        np.reshape(args.rotation, (3, 3)),
        args.position,
        args.scale,
        args.maxgap,
        args.time_unit,
        args.stage,
        args.segment,
    )
    path = folder()
    path.mkdir(parents=True)
    (path / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    np.savetxt(
        path / "aligned.csv",
        data,
        delimiter=",",
        header="t,rx,ry,rz,mx,my,mz,ex,ey,ez",
        comments="",
    )
    print(path, report)
