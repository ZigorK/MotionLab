"""Контрольный стенд приводов по CONTROL_PROTOCOL.md. Без камеры и Qt."""

import argparse
import csv
import json
from dataclasses import asdict

import numpy as np

from .arm import LIMITS, PARTS
from .arm_reference import CONTROL, DEVELOPMENT, analytic, images
from .control import offline_plan
from .response import harmonic
from .retarget import Replay, Tracker
from .session import folder
from .validation import metrics

MODES = ("position", "predict", "offline")
JOINTS = ("shoulder", "elbow", "wrist")
CHANNELS = JOINTS + tuple(
    b + "_" + v for b in PARTS for v in ("ax", "ay", "az", "wx", "wy", "wz")
)
TOLERANCES = np.array([np.deg2rad(1)] * 3 + ([0.1] * 3 + [0.01] * 3) * 3)
T = np.arange(6000) * 0.001
WINDOW = slice(2000, None)


def simulate(frames, mode):
    """Ни задание, ни его производные не передаются контроллеру."""
    tracker = Tracker(tau=0.035 if mode == "position" else 0.0)
    time = []
    commands = []
    for stamp, p in frames:
        commands.append(tracker.update_joints(p, (1280, 720), stamp))
        time.append(stamp)
    cmds = np.asarray(commands)
    plan = offline_plan(time, cmds) if mode == "offline" else None
    samples = np.full((len(T), 21), np.nan)
    torque = np.full((len(T), 3), np.nan)

    def capture(i, d, imu):
        if abs(d.time - T[i]) > 1.0e-8:
            raise ValueError("Разрыв времени симуляции")
        samples[i, :3] = d.qpos
        samples[i, 3:] = imu[1:]
        torque[i] = d.actuator_force

    sim = Replay(control=mode, plan=plan, trace=capture)
    for t, q in zip(time, cmds, strict=True):
        sim.advance(t, q)
    if not np.isfinite(samples).all() or not np.isfinite(torque).all():
        raise ValueError("Нет полной записи")
    bounds = sim.e.m.actuator_forcerange[:, 1]
    if np.any(abs(torque) > bounds + 1e-8):
        raise ValueError("Превышен момент")
    summary = {
        "frames": len(cmds) - 1,
        "accepted": np.isfinite(cmds[:-1]).sum(0).tolist(),
        "max_torque_Nm": np.max(abs(torque), axis=0).tolist(),
        "saturation_fraction": np.mean(abs(torque) >= bounds - 1.0e-7, axis=0).tolist(),
        "joint_limit_excess_rad": np.maximum(
            0.0, np.max(abs(samples[:, :3]), axis=0) - LIMITS
        ).tolist(),
        "peak_specific_force": [],
        "peak_omega": [],
    }
    for i in range(3):
        j = 3 + 6 * i
        for key, k in (("peak_specific_force", j), ("peak_omega", j + 3)):
            summary[key].append(
                float(np.linalg.norm(samples[:, k : k + 3], axis=1).max())
            )
    return samples, torque, summary


def reference(trial):
    ref = analytic(trial, T)
    scales = np.ptp(ref[WINDOW], axis=0) * 0.5
    scales[:3] = trial.amplitude
    return ref, scales


def compare(trial, samples, ref, scales):
    report = {}
    for j, key in enumerate(CHANNELS):
        y, r = samples[:, j], ref[:, j]
        m = metrics(
            y[WINDOW], r[WINDOW], 1000, float(scales[j]) or 1.0, float(TOLERANCES[j])
        )
        m["unit"] = "rad" if j < 3 else "m/s²" if (j - 3) % 6 < 3 else "rad/s"
        m["all_rmse"] = float(np.sqrt(np.mean((y - r) ** 2)))
        m["all_peak_error"] = float(np.max(abs(y - r)))
        if j < 3 and trial.amplitude[j]:
            hz = trial.hz[j]
            amp = harmonic(T[WINDOW], y[WINDOW], hz)
            m["phase_ms"] = float(-np.angle(amp) * 1000 / (2 * np.pi * hz))
            m["gain"] = float(abs(amp) / trial.amplitude[j])
        report[key] = m
    return report


def run_trial(trial, root, modes=MODES):
    ref, scales = reference(trial)
    results = {}
    np.savetxt(
        root / (trial.name + "-ref.csv"),
        np.column_stack([T, ref]),
        delimiter=",",
        comments="",
        header="sim_s," + ",".join(CHANNELS),
        fmt="%.11g",
    )
    for mode in modes:
        y, tau, details = simulate(images(trial), mode)
        details["channels"] = compare(trial, y, ref, scales)
        results[mode] = details
        title = "sim_s," + ",".join(CHANNELS) + ",shoulder_Nm,elbow_Nm,wrist_Nm"
        np.savetxt(
            root / f"{trial.name}-{mode}.csv",
            np.column_stack([T, y, tau]),
            delimiter=",",
            comments="",
            header=title,
            fmt="%.11g",
        )
        m = details["channels"]["elbow"]
        print(
            f"{trial.name:12} {mode:9} локоть {m['accuracy']:6.2f}%   {m['phase_ms']:7.2f} мс   пик момента {np.round(details['max_torque_Nm'], 2)} Н·м",
            flush=True,
        )
    return results


def run(control=False, root=None):
    root = root or folder()
    root.mkdir(parents=True)
    cases = CONTROL if control else DEVELOPMENT
    report = {
        "series": "control" if control else "development",
        "external": False,
        "cases": [asdict(trial) for trial in cases],
        "results": {},
    }
    print(root, report["series"], flush=True)
    for trial in cases:
        report["results"][trial.name] = run_trial(trial, root)
    (root / "drives.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (root / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        keys = [
            "unit",
            "scale",
            "tolerance",
            "rmse",
            "mae",
            "nrmse",
            "accuracy",
            "passed",
            "maximum",
            "all_rmse",
            "all_peak_error",
            "phase_ms",
            "gain",
        ]
        writer.writerow(["case", "mode", "channel", *keys])
        for name, group in report["results"].items():
            for mode, data in group.items():
                for channel, m in data["channels"].items():
                    writer.writerow([name, mode, channel, *[m.get(k) for k in keys]])
    from .drive_report import chart

    chart(report, root / "comparison.png")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--control", action="store_true", help="Отдельная серия контрольных движений"
    )
    run(parser.parse_args().control)
