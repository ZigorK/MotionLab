"""Офлайн-проверка ориентиров кисти. Не создаёт команд или измерений IMU."""

import argparse
import json
from pathlib import Path

import numpy as np

from .retarget import wrap

FINGERS = ("index", "little", "thumb")


def directions(points, size, right=True):
    """Направления от запястья к пальцам при доступном предплечье, рад."""
    values = np.full(3, np.nan)
    if points is None:
        return values
    idx = np.array([14, 16, 20, 18, 22]) - (0 if right else 1)
    a = np.asarray(points, dtype=float)[idx]
    xy = a[:, :2]
    ok = (
        np.isfinite(a).all(axis=1)
        & (a[:, 3] >= 0.55)
        & (xy >= 0).all(axis=1)
        & (xy < size).all(axis=1)
    )
    if not ok[:2].all() or np.linalg.norm(xy[0] - xy[1]) < 4:
        return values
    delta = xy[2:] - xy[1]
    use = ok[2:] & (np.linalg.norm(delta, axis=1) >= 4)
    values[use] = np.arctan2(delta[use, 0], delta[use, 1])
    return values


def compare(t, index, other):
    """Оценка постоянного углового смещения только по первой половине."""
    both = np.isfinite(index) & np.isfinite(other)
    train = (t < 16) & both
    test = (t >= 16) & both
    missing = ~np.isfinite(index) & np.isfinite(other)
    result = {
        "extra_frames": int(missing.sum()),
        "fit_frames": int(train.sum()),
        "test_frames": int(test.sum()),
        "offset_deg": None,
        "mae_deg": None,
        "p95_abs_deg": None,
        "max_abs_deg": None,
    }
    errors = np.full(len(t), np.nan)
    if train.sum() < 10:
        return result, errors
    z = np.mean(np.exp(1j * (index[train] - other[train])))
    if abs(z) < 1e-8:
        return result, errors
    offset = np.angle(z)
    result["offset_deg"] = float(np.degrees(offset))
    if test.any():
        errors[test] = np.degrees(wrap(other[test] + offset - index[test]))
        abs_err = abs(errors[test])
        result.update(
            mae_deg=float(abs_err.mean()),
            p95_abs_deg=float(np.percentile(abs_err, 95)),
            max_abs_deg=float(max(abs_err)),
        )
    return result, errors


def analyze(root):
    root = Path(root)

    def read(name):
        return json.loads((root / name).read_text())

    size = read("camera.json")["size"]
    right = read("settings.json")["right"]
    start = read("guided.json")["first_cue_monotonic"]
    with (root / "frames.jsonl").open() as stream:
        samples = [
            (r["received"] - start, *directions(r["points"], size, right))
            for r in map(json.loads, stream)
            if 0 <= r["received"] - start < 32
        ]
    if not samples:
        raise ValueError("Нет кадров в интервале задания")
    a = np.asarray(samples)
    t, index = a[:, :2].T
    if np.any(np.diff(t) <= 0):
        raise ValueError("Нарушена хронология эксперимента")
    report = {
        "right": right,
        "frames": len(t),
        "split_s": 16,
        "visible": dict(
            zip(FINGERS, np.isfinite(a[:, 1:]).sum(axis=0).tolist(), strict=True)
        ),
    }
    cols = [t, *np.degrees(a[:, 1:]).T]
    for j, key in enumerate(FINGERS[1:], 2):
        report[key], errors = compare(t, index, a[:, j])
        cols.append(errors)
    np.savetxt(
        root / "wrist.csv",
        np.column_stack(cols),
        delimiter=",",
        comments="",
        header="t_s,index_deg,little_deg,thumb_deg,little_test_error_deg,thumb_test_error_deg",
    )
    (root / "wrist.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(analyze(parser.parse_args().folder))
