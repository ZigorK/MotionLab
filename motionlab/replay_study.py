"""Сравнение приводов на одних и тех же командах. Вход не изменяется."""

import csv
import json
from pathlib import Path

import numpy as np

from .arm import PARTS
from .arm_results import JOINTS, PROTOCOL, delay_ms, indicators
from .control import offline_plan
from .drive_study import MODES
from .physics import Mount
from .retarget import Replay, joint_targets
from .session import folder


def _observe(bounds, peak_torque, clipped, peak_force):
    """Отдельный накопитель для каждого прогона, до прореживания IMU."""

    def record(i, data, imu):
        tau = abs(data.actuator_force)
        np.maximum(peak_torque, tau, out=peak_torque)
        np.add(clipped, tau >= bounds - 1e-7, out=clipped)
        force = imu[1:].reshape(3, 6)[:, :3]
        np.maximum(peak_force, np.sum(force**2, axis=1), out=peak_force)

    return record


def compare_recording(root, stop=lambda: False, progress=None):
    root = Path(root)
    settings = json.loads((root / "settings.json").read_text())
    if settings.get("preview"):
        raise ValueError("Для сравнения нужны команды руки")
    timeline = []
    targets = []
    with (root / "frames.jsonl").open() as stream:
        for frame in map(json.loads, stream):
            timeline.append(frame["time"])
            targets.append(joint_targets(frame))
    t = np.array(timeline, float)
    q = np.array(targets, float)
    if (
        len(t) < 4
        or not np.isfinite(t).all()
        or not np.isfinite(q).any()
        or np.isinf(q).any()
    ):
        raise ValueError("Нужно не менее четырёх кадров и хотя бы одна цель")
    sim = np.rint((t - t[0]) * 1000).astype(int)
    if np.any(np.diff(sim) <= 0) or np.any(np.diff(sim) > 3000):
        raise ValueError("Проверьте метки • между кадрами должно быть от 1 мс до 3 с")
    mounts = None
    if settings.get("mounts"):
        mounts = [
            Mount(name=b, body=b, pos=p, quat=r)
            for b, (p, r) in zip(PARTS, settings["mounts"], strict=True)
        ]
    proto = settings.get("analysis_protocol", PROTOCOL)
    report = {
        "source": root.name,
        "source_control": settings.get("control", "position"),
        "frames": len(q),
        "samples": int(sim[-1]),
        "protocol": proto,
        "external": False,
        "retrospective": "analysis_protocol" not in settings,
        "results": {},
    }
    # На каждом шаге накапливаем метрики, для графиков оставляем углы на кадрах.
    curves = {"time_s": sim / 1000, "target": np.degrees(q)}
    for k, mode in enumerate(MODES):
        if stop():
            raise InterruptedError("Сравнение остановлено")
        if progress:
            progress(k, mode)
        plan = offline_plan(t, q) if mode == "offline" else None
        replay = Replay(
            lengths=settings["lengths"], mounts=mounts, control=mode, plan=plan
        )
        bounds = replay.e.m.actuator_forcerange[:, 1]
        peak_force = np.zeros(3)
        peak_torque = np.zeros(3)
        clipped = np.zeros(3, int)
        tips = []
        actual = []

        replay.trace = _observe(bounds, peak_torque, clipped, peak_force)
        for stamp, target in zip(t, q, strict=True):
            if stop():
                raise InterruptedError("Сравнение остановлено")
            row, _ = replay.advance(stamp, target)
            actual.append(row["actual"])
            if row["tip_error"] is not None:
                tips.append(row["tip_error"] * 100)
        actual = np.array(actual)
        curves[mode] = np.degrees(actual)
        joints = []
        for i in range(3):
            valid = np.isfinite(q[:, i])
            diff = np.degrees(actual[valid, i] - q[valid, i])
            m = indicators(
                diff,
                curves["target"][valid, i],
                proto["angle_deg"],
                proto["angle_tol_deg"],
            )
            joints.append(
                {
                    "tracked": int(valid.sum()),
                    "metrics": m,
                    "peak_force": float(np.sqrt(peak_force[i])),
                    "torque_nm": float(peak_torque[i]),
                    "saturated_ms": int(clipped[i]),
                    "lag_ms": delay_ms(curves["time_s"], q[:, i], actual[:, i]),
                }
            )
        report["results"][mode] = {
            "joints": joints,
            "tip_frames": len(tips),
            "tip_rmse_cm": float(np.sqrt(np.mean(np.square(tips)))) if tips else None,
        }
    if stop():
        raise InterruptedError("Сравнение остановлено")
    dest = folder()
    dest.mkdir(parents=True)
    (dest / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (dest / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        keys = ["mae", "rmse", "maximum", "nrmse", "accuracy", "passed"]
        writer.writerow(
            [
                "mode",
                "joint",
                "valid_frames",
                "mae_deg",
                "rmse_deg",
                "peak_deg",
                *keys[3:],
                "lag_ms",
                "torque_Nm",
                "saturation_ms",
                "peak_norm_m_s2",
                "tip_rmse_cm",
            ]
        )
        for mode, group in report["results"].items():
            for joint, row in zip(JOINTS, group["joints"], strict=True):
                writer.writerow(
                    [
                        mode,
                        joint,
                        row["tracked"],
                        *[row["metrics"].get(key) for key in keys],
                        row["lag_ms"],
                        row["torque_nm"],
                        row["saturated_ms"],
                        row["peak_force"],
                        group["tip_rmse_cm"],
                    ]
                )
    names = ["time_s"] + [
        k + "_" + axis + "_deg"
        for k in ("target", *MODES)
        for axis in ("shoulder", "elbow", "wrist")
    ]
    np.savetxt(
        dest / "angles.csv",
        np.column_stack(list(curves.values())),
        delimiter=",",
        header=",".join(names),
        comments="",
    )
    return dest, report, curves


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(
        compare_recording(
            parser.parse_args().folder,
            progress=lambda i, k: print(i + 1, k, flush=True),
        )[0]
    )
