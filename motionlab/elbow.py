"""Внутренняя проверка изменения угла локтя по двум виртуальным гироскопам."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

STAGES = ("raw", "calibrated", "filtered")


def integrate(t, upper_y, forearm_y, at):
    """Радианы относительно первой метки at. Оси суставов направлены вдоль −Y."""
    t, upper_y, forearm_y, at = (
        np.asarray(a, dtype=float) for a in (t, upper_y, forearm_y, at)
    )
    if any(
        v.ndim != 1 or not np.isfinite(v).all() for v in (t, upper_y, forearm_y, at)
    ):
        raise ValueError("Ожидались конечные одномерные ряды")
    if (
        min(len(t), len(at)) < 2
        or upper_y.shape != t.shape
        or forearm_y.shape != t.shape
    ):
        raise ValueError("Неполные измерения")
    if (
        np.any(np.diff(t) <= 0)
        or np.any(np.diff(at) <= 0)
        or at[0] < t[0]
        or at[-1] > t[-1]
    ):
        raise ValueError("Нарушена синхронизация")
    q = cumulative_trapezoid(upper_y - forearm_y, t, initial=0)
    sampled = np.interp(at, t, q)
    return sampled - sampled[0]


def analyze(root):
    root = Path(root)
    settings = json.loads((root / "settings.json").read_text())
    if settings["kin"] or settings["mounts"] is not None:
        raise ValueError("Требуется динамическая рука со штатными площадками")
    fs = settings["config"]["profile"]["fs"]
    cue = json.loads((root / "guided.json").read_text())["first_cue_monotonic"]
    with (root / "frames.jsonl").open() as f:
        frames = [
            (r["sim_s"], r["actual"][1])
            for r in map(json.loads, f)
            if 0 <= r["received"] - cue < 32
        ]
    u, fm = [
        np.genfromtxt(root / (name + ".csv"), delimiter=",", names=True, ndmin=1)
        for name in ("upper", "forearm")
    ]
    t = u["time_s"]
    if (
        len(t) < 2
        or not np.array_equal(t, fm["time_s"])
        or not np.allclose(np.diff(t), 1 / fs, atol=1e-8, rtol=0)
    ):
        raise ValueError("Пропуск или рассогласование меток IMU")
    common = [(s, a) for s, a in frames if t[0] <= s <= t[-1]]
    if len(common) < 2:
        raise ValueError("Нет общего интервала")
    at, actual = np.asarray(common).T
    ref = actual - actual[0]
    report = {
        "reference": "MuJoCo relative elbow angle",
        "external": False,
        "fs_hz": fs,
        "frames": len(frames),
        "compared": len(at),
        "start_sim_s": float(at[0]),
        "end_sim_s": float(at[-1]),
    }
    data = [at, ref]
    for stage in STAGES:
        key = stage + "_wy"
        q = integrate(t, u[key], fm[key], at)
        err = np.degrees(q - ref)
        report[stage] = {
            "rmse_deg": float(np.sqrt(np.mean(err**2))),
            "mae_deg": float(np.mean(abs(err))),
            "max_abs_deg": float(max(abs(err))),
            "end_error_deg": float(err[-1]),
        }
        data.append(q)
    np.savetxt(
        root / "elbow.csv",
        np.column_stack(data),
        delimiter=",",
        comments="",
        header="sim_s,reference_rad,raw_rad,calibrated_rad,filtered_rad",
    )
    (root / "elbow.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    plot(root, data)
    return report


def plot(root, data):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 6), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True)
    t = data[0] - data[0][0]
    ref = np.degrees(data[1])
    top.plot(t, ref, color="#142946", lw=2.3, label="MuJoCo")
    for x, label, color in zip(
        data[2:],
        ("Исходные", "Калиброванные", "После ФНЧ"),
        ("#c95622", "#087b6f", "#7761b1"),
        strict=True,
    ):
        top.plot(t, np.degrees(x), lw=1, color=color, label=label)
        bottom.plot(t, np.degrees(x) - ref, lw=1, color=color)
    top.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1))
    top.set_ylabel("Изменение угла, °")
    bottom.set(ylabel="Ошибка, °", xlabel="Время симуляции от первого сравнения, с")
    for ax in (top, bottom):
        ax.grid(alpha=0.22)
        ax.set_xlim(0, t[-1])
    fig.suptitle("Угол локтя по двум виртуальным гироскопам   /   Внутренняя проверка")
    fig.savefig(root / "elbow.png", dpi=140)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    result = analyze(parser.parse_args().folder)
    for name in STAGES:
        print(name, "RMSE, °", round(result[name]["rmse_deg"], 4))
    print("Сравнение с MuJoCo. Внешняя валидация не выполнена.")
