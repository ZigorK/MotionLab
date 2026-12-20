"""Офлайн-разбор проекции правого локтя в записях motionlab.guided."""

import argparse
import json
from pathlib import Path

import numpy as np

from .arm import LIMITS
from .lift import MAX_GAP, projection

LOW, HIGH, HOLD = 35.0, 90.0, 0.20


def repetitions(times, flexion):
    """Ищем устойчивую последовательность разгибание → сгибание → разгибание."""
    ts, angles = np.asarray(times, float), np.asarray(flexion, float)
    if ts.ndim != 1 or ts.shape != angles.shape:
        raise ValueError("Нужны два одномерных ряда одинаковой длины")
    if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError("Нарушена хронология эксперимента")
    events = []
    state = 0
    since = None
    for i, angle in enumerate(angles):
        if (i and ts[i] - ts[i - 1] > MAX_GAP) or not np.isfinite(angle):
            state, since = 0, None
        if not np.isfinite(angle):
            continue
        reached = angle >= HIGH if state == 1 else angle <= LOW
        if not reached:
            since = None
            continue
        if since is None:
            since = i
        if ts[i] - ts[since] + 1e-9 < HOLD:
            continue
        if state == 0:
            state = 1
        elif state == 1:
            bent = since
            state = 2
        else:
            peak = bent + int(np.argmax(angles[bent:since]))
            events.append(
                {
                    "bent_s": float(ts[bent]),
                    "peak_s": float(ts[peak]),
                    "peak_deg": float(angles[peak]),
                    "return_s": float(ts[since]),
                }
            )
            state = 1
        since = None
    return events


def measure(rows, start):
    rows = [r for r in rows if 0 <= r["received"] - start < 32]
    if not rows:
        raise ValueError("В интервале опыта нет кадров")
    t = np.array([r["received"] - start for r in rows])
    points = [projection(r) for r in rows]
    shoulder, flex = np.array([p or (np.nan, np.nan) for p in points]).T
    target = np.degrees(
        [r["target"][1] if r["target"] is not None else np.nan for r in rows]
    )
    actual = np.degrees([r["actual"][1] for r in rows])
    limit = float(np.degrees(LIMITS[1]))
    events = repetitions(t, flex)

    def spread(x):
        return np.percentile(x, [5, 95]).tolist() if len(x) else None

    intervals = []
    for i in range(4):
        window = (t >= 8 * i) & (t < 8 * (i + 1))
        valid = window & np.isfinite(flex)

        intervals.append(
            {
                "window": i + 1,
                "frames": int(window.sum()),
                "observed": int(valid.sum()),
                "shoulder_p05_p95_deg": spread(shoulder[valid]),
                "flexion_p05_p95_deg": spread(flex[valid]),
                "over_limit": int((valid & (flex > limit)).sum()),
            }
        )

    def rmse(delta):
        finite = delta[np.isfinite(delta)]
        return float(np.sqrt(np.mean(finite**2))) if len(finite) else None

    report = {
        "rmse_signed_tracking_deg": rmse(actual - target),
        "rmse_projection_to_model_deg": rmse(abs(actual) - flex),
        "rmse_projection_to_command_deg": rmse(abs(target) - flex),
        "analysis": "exploratory_2d_right_elbow",
        "timebase": "received - first_cue_monotonic",
        "low_deg": LOW,
        "high_deg": HIGH,
        "hold_s": HOLD,
        "max_gap_s": MAX_GAP,
        "model_limit_deg": limit,
        "frames": len(rows),
        "observed": int(np.isfinite(flex).sum()),
        "over_limit": int((flex > limit).sum()),
        "at_command_limit": int(
            np.isclose(abs(target), limit, atol=1e-7, rtol=0).sum()
        ),
        "intervals": intervals,
        "repetitions": events,
    }
    return report, np.column_stack((t, shoulder, flex, target, actual))


def save_plot(path, report, data):
    from matplotlib.figure import Figure

    # Разорвать линии при большом интервале между полученными кадрами.
    gaps = np.flatnonzero(np.diff(data[:, 0]) > MAX_GAP) + 1
    t, _, flex, target, actual = np.insert(data, gaps, np.nan, axis=0).T
    fig = Figure(figsize=(12, 6), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[2.5, 1])
    top.plot(t, flex, color="#0c776c", lw=2, label="Проекция по точкам")
    top.plot(t, abs(target), color="#cb5c23", ls="--", label="Команда")
    top.plot(t, abs(actual), color="#374b91", lw=1.2, label="MuJoCo")
    limit = report["model_limit_deg"]
    top.axhspan(limit, 180, color="#b55120", alpha=0.1, label=f"Выше {limit:.1f}°")
    for i, e in enumerate(report["repetitions"], 1):
        top.text(e["peak_s"], e["peak_deg"] + 4, str(i), ha="center", weight="bold")
    top.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    top.set(ylabel="Сгибание локтя, °", ylim=(-5, 185))
    bottom.plot(t, actual - target, color="#374b91", lw=1.2)
    bottom.axhline(0, color="gray", lw=0.8)
    bottom.set(
        ylabel="Модель − команда\nсо знаком, °",
        xlabel="Время получения кадра от первой подсказки, с",
    )
    for ax in (top, bottom):
        ax.set_xticks(np.arange(0, 33, 2))
        ax.set_xlim(0, 32)
        ax.grid(alpha=0.2)
    fig.suptitle("Правый локоть   /   Анализ проекции в плоскости кадра", weight="bold")
    fig.savefig(path, dpi=140)


def analyze(root):
    root = Path(root)
    if not json.loads((root / "settings.json").read_text())["right"]:
        raise ValueError("Нужна запись правой руки")
    start = json.loads((root / "guided.json").read_text())["first_cue_monotonic"]
    with (root / "frames.jsonl").open() as f:
        return export(root, map(json.loads, f), start)


def export(root, rows, start):
    report, data = measure(rows, start)
    save_plot(root / "curl.png", report, data)
    np.savetxt(
        root / "curl.csv",
        data,
        delimiter=",",
        comments="",
        header="received_s,shoulder_deg,flexion_deg,target_signed_deg,actual_signed_deg",
    )
    (root / "curl.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = analyze(args.folder)
    print("Сгибаний по проекции", len(result["repetitions"]))
    print("Выше предела модели", result["over_limit"], "из", result["observed"])
    print(args.folder / "curl.png")
