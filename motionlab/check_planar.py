"""Контроль геометрии на синтетических проекциях с известным углом локтя."""

import json
from pathlib import Path

import numpy as np

from .retarget import Replay, Tracker

CASES = ("static", "spike", "fast", "fast_spike", "scale", "angle_only")


def project_elbow(apparent, scale=1.0):
    """Известная геометрия локтя, ось Y изображения направлена вниз."""
    points = np.zeros((33, 4))
    points[[12, 14, 16, 20], 3] = 0.99
    points[12, :2] = [320, 50]
    points[14, :2] = [320, 205]
    direction = np.array([np.sin(apparent), np.cos(apparent)])
    points[16, :2] = points[14, :2] + 130 * scale * direction
    points[20, :2] = points[16, :2] + 60 * direction
    return points


def sequence(case, fps=30):
    """Фиксированная камера. Угол задания не передаётся трекеру."""
    if case not in CASES:
        raise ValueError("Неизвестный сценарий")
    for i in range(2 * fps):
        t = i / fps
        angle = np.sin(4 * np.pi * t) if case in ("fast", "fast_spike") else 0.0
        # Наблюдение с испорченным звеном. Истинная поза не меняется.
        damaged = i == fps and case in ("spike", "fast_spike", "angle_only")
        apparent = angle + (np.deg2rad(40) if damaged else 0.0)
        scale = 0.5 if damaged and case != "angle_only" else 1.0
        if case == "scale" and i >= fps:
            scale = 0.6
        points = project_elbow(apparent, scale)
        yield t, points, angle, damaged


def evaluate(case, enabled):
    tracker = Tracker(planar_check=enabled)
    replay = Replay()
    errors = []
    velocity = []
    flags = []
    observed = 0
    for t, p, q_ref, damaged in sequence(case):
        target = tracker.update_joints(p, (640, 480), t)
        state, imu = replay.advance(t, target)
        if tracker.rejected:
            flags.append(t)
        observed += int(state["observed"][1])
        errors.append(np.degrees(state["actual"][1] - q_ref))
        if imu:
            # Два идеальных гироскопа плеча и предплечья, ось +Y.
            v = np.asarray(imu)
            velocity.extend(v[:, 5] - v[:, 11])
    return {
        "frames": len(errors),
        "observed": observed,
        "flagged_s": flags,
        "rmse_deg": float(np.sqrt(np.mean(np.square(errors)))),
        "max_abs_deg": float(np.max(np.abs(errors))),
        "peak_rate_rad_s": float(np.max(np.abs(velocity))),
    }


def run():
    return {
        case: {
            mode: evaluate(case, enabled)
            for mode, enabled in (("normal", False), ("planar", True))
        }
        for case in CASES
    }


if __name__ == "__main__":
    from .session import folder

    output = Path(folder())
    output.mkdir(parents=True)
    results = run()
    (output / "planar.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print("Синтетические точки, 30 Гц. RMSE локтя по всем кадрам в градусах.")
    for name, pair in results.items():
        print(
            f"{name:12}  {pair['normal']['rmse_deg']:.3f} → {pair['planar']['rmse_deg']:.3f}   пропуски проверки {len(pair['planar']['flagged_s'])}"
        )
    print(output / "planar.json")
