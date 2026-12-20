"""Частотный отклик переноса движения на модели локтя без камеры."""

import csv
import json

import numpy as np

from .check_planar import project_elbow
from .retarget import Replay, Tracker

FREQUENCIES = (0.5, 1.0, 2.0, 3.0)
RATES = (30, 60)


def harmonic(t, y, hz):
    """Комплексная амплитуда в базисе sin и cos с учётом постоянной части."""
    phase = 2 * np.pi * hz * np.asarray(t)
    design = np.column_stack((np.sin(phase), np.cos(phase), np.ones(len(t))))
    (a, b, _), _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != 3 or not np.isfinite([a, b]).all() or np.hypot(a, b) < 1e-10:
        raise ValueError("Нельзя оценить фазу")
    return complex(a, b)


def response(hz, fps):
    """Синус 1 рад. Две секунды установления, четыре секунды измерения."""
    if hz not in FREQUENCIES or fps not in (25, *RATES):
        raise ValueError("Вне частот контрольного опыта")
    tracker = Tracker()
    replay = Replay()
    t = np.arange(6000) / 1000
    camera = np.arange(6 * fps) / fps
    ticks = np.rint(camera * 1000).astype(int)
    targets = np.empty(len(camera))
    ref = np.sin(2 * np.pi * hz * t)
    held = np.empty_like(t)
    actual = np.empty_like(t)
    i = 0
    for tick, time in enumerate(t):
        command = None
        if i < len(ticks) and tick == ticks[i]:
            angle = np.sin(2 * np.pi * hz * camera[i])
            command = tracker.update_joints(project_elbow(angle), (640, 480), camera[i])
            if not np.isfinite(command).all():
                raise ValueError("Потеря измерения в контрольном опыте")
            targets[i] = command[1]
            i += 1
        state, _ = replay.advance(time, command)
        held[tick] = state["drive"][1]
        actual[tick] = state["actual"][1]
    measured = t >= 2
    frames = camera >= 2
    amp = harmonic(camera[frames], targets[frames], hz)
    actuator = harmonic(t[measured], held[measured], hz)
    output = harmonic(t[measured], actual[measured], hz)

    def delay(z):
        return float(-np.angle(z) * 1000 / (2 * np.pi * hz))

    err = np.degrees(actual - ref)
    result = {
        "frequency_hz": hz,
        "fps": fps,
        "filter_ms": delay(amp),
        "hold_ms": delay(actuator / amp),
        "dynamics_ms": delay(output / actuator),
        "total_ms": delay(output),
        "gain": abs(output),
        "filter_gain": abs(amp),
        "hold_gain": abs(actuator / amp),
        "dynamics_gain": abs(output / actuator),
        "rmse_deg": float(np.sqrt(np.mean(err[measured] ** 2))),
        "max_abs_deg": float(np.max(np.abs(err[measured]))),
        "all_rmse_deg": float(np.sqrt(np.mean(err**2))),
    }
    return result, np.column_stack([t, ref, held, actual])


def run(root):
    from matplotlib.figure import Figure

    root.mkdir(parents=True)
    records = []
    fig = Figure(figsize=(11, 7), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    top = fig.add_subplot(grid[0, :])
    gain = fig.add_subplot(grid[1, 0])
    delay = fig.add_subplot(grid[1, 1])
    for fps, color in zip(RATES, ("#006e71", "#b44e22"), strict=True):
        group = []
        for hz in FREQUENCIES:
            result, data = response(hz, fps)
            group.append(result)
            np.savetxt(
                root / f"{fps}fps-{hz:g}Hz.csv",
                data,
                delimiter=",",
                comments="",
                header="t_s,analytic_rad,drive_rad,model_rad",
            )
            if hz == 2:
                t, ref, drive, angle = data[2000:3000].T
                if fps == 30:
                    top.plot(t, ref, color="#142946", label="Задание")
                    top.step(
                        t,
                        drive,
                        where="post",
                        color="#8975b3",
                        alpha=0.85,
                        label="Привод при 30 кадр/с",
                    )
                top.plot(t, angle, color=color, label=f"Модель при {fps} кадр/с")
        records.extend(group)
        for ax, key in ((gain, "gain"), (delay, "total_ms")):
            ax.plot(
                FREQUENCIES,
                [r[key] for r in group],
                marker="o",
                color=color,
                label=f"{fps} кадр/с",
            )
            ax.set_xticks(FREQUENCIES)
            ax.set_xlabel("Частота движения, Гц")
            ax.set_ylim(bottom=0)
            ax.legend(frameon=False, loc="lower left")
            ax.grid(alpha=0.22)
    gain.set_ylabel("Отношение амплитуд")
    delay.set_ylabel("Фазовая задержка, мс")
    top.set(xlabel="Время симуляции, с", ylabel="Угол локтя, рад")
    top.grid(alpha=0.22)
    top.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1))
    fig.suptitle(
        "Отклик модели локтя   /   Синтетические точки, на верхнем графике 2 Гц"
    )
    fig.savefig(root / "response.png", dpi=140)
    (root / "response.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    with (root / "response.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return records


if __name__ == "__main__":
    from .session import folder

    dest = folder()
    run(dest)
    print(dest)
    print((dest / "response.csv").read_text())
