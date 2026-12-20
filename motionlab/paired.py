"""Пилотный опыт подъёма руки и телефона. Без подгонки сдвига и ориентации."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid


def relative(t, rate, at):
    """Интеграл компоненты угловой скорости в радианах, общий ноль в начале цикла."""
    t, rate, at = (np.asarray(x, float) for x in (t, rate, at))
    if (
        t.ndim != 1
        or rate.shape != t.shape
        or at.ndim != 1
        or len(t) < 2
        or len(at) < 2
        or not all(np.isfinite(x).all() for x in (t, rate, at))
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(at) <= 0)
        or t[0] > at[0]
        or t[-1] < at[-1]
    ):
        raise ValueError("Нет полных синхронных рядов")
    part = slice(
        np.searchsorted(t, at[0], side="right") - 1, np.searchsorted(t, at[-1]) + 1
    )
    if np.max(np.diff(t[part])) > 0.05:
        raise ValueError("Пропуск IMU более 50 мс")
    a = np.interp(at, t[part], cumulative_trapezoid(rate[part], t[part], initial=0))
    return a - a[0]


def score(a, b):
    e = np.degrees(a - b)
    rmse = float(np.sqrt(np.mean(e**2)))
    return {
        "rmse_deg": rmse,
        "mae_deg": float(np.mean(abs(e))),
        "max_deg": float(max(abs(e))),
        "accuracy": max(0.0, 100.0 * (1 - rmse / 90)),
        "passes_9deg": rmse <= 9,
    }


def direction(screen):
    if screen not in {"person", "camera"}:
        raise ValueError("Укажите направление экрана")
    return 1 if screen == "person" else -1


def compare(tv, wy, tp, wz, sign, start, duration, fs):
    """Интегралы в общей шкале, одинаковый расчёт в потоке и после записи."""
    at = start + np.arange(int(duration * fs)) / fs
    virt = relative(tv, wy, at)
    ref = relative(tp, wz * sign, at)
    return at, virt, ref


def quality(virt, ref, complete, elbow_frames):
    if not complete:
        return "Неполный цикл"
    if not elbow_frames:
        return "Локоть не наблюдался"
    if min(np.max(virt), np.max(ref)) < np.deg2rad(60):
        return "Подъём менее 60°"
    if max(abs(virt[-1]), abs(ref[-1])) > np.deg2rad(24):
        return "Нет возврата к исходной позе"
    return None


class LiveComparison:
    """Ограниченные очереди двух производителей. Чтение снимка из потока GUI."""

    def __init__(self, screen, fs):
        from collections import deque
        from threading import Lock

        self.sign = direction(screen)
        self.fs = fs
        self.lock = Lock()
        self.model = deque(maxlen=1500)
        self.phone = deque(maxlen=160)
        self.origin = None

    def add_model(self, frame, samples):
        from .arm import PARTS
        from .experiments import AXES

        if self.origin is None:
            self.origin = frame["received"]
        if not len(samples):
            return
        # В каждой тройке блоков идут raw, calibrated, filtered.
        column = 1 + (3 * PARTS.index("forearm") + 1) * len(AXES) + AXES.index("wy")
        block = np.column_stack((samples[:, 0] + self.origin, samples[:, column]))
        with self.lock:
            self.model.append(block)

    def add_phone(self, rows, offset):
        if len(rows):
            block = np.column_stack((rows[:, 0] + offset, rows[:, 3]))
            with self.lock:
                self.phone.append(block)

    def estimate(self, start, now):
        with self.lock:
            model = [b for b in self.model if b[-1, 0] >= start - 0.1]
            phone = [b for b in self.phone if b[-1, 0] >= start - 0.1]
        if not model or not phone:
            return None
        last = min(model[-1][-1, 0], phone[-1][-1, 0], now)
        duration = min(last - start, 12.0)
        if duration < 2:
            return None
        if now - last > 1:
            raise ValueError("Ожидание свежих данных обоих датчиков")
        tv, wy = np.vstack(model).T
        tp, wz = np.vstack(phone).T
        _, virt, ref = compare(
            tv - start, wy, tp - start, wz, self.sign, 0, duration, self.fs
        )
        if min(virt.max(), ref.max()) < np.deg2rad(15):
            return None
        metrics = score(virt, ref)
        metrics["passes_9deg"] = None
        return dict(metrics, seconds=duration)


def analyze(root, screen=None):
    """Диагностика, без утверждения о жёсткости крепления телефона."""
    from matplotlib.figure import Figure

    root = Path(root)
    meta = json.loads((root / "pilot.json").read_text())
    phone = root.parent / Path(meta["phone"]).name
    screen = screen or meta.get("screen")
    sign = direction(screen)
    baseline = direction(meta.get("screen", "camera"))
    cfg = json.loads((root / "settings.json").read_text())
    if cfg["kin"] or cfg["mounts"] or not cfg["right"] or meta["period"] != 12:
        raise ValueError("Нужны штатные датчики правой руки и 12-секундные циклы")
    if not meta.get("stopped") or not meta.get("cue") or meta.get("error"):
        raise ValueError("Опыт не завершён или нет отсчёта")
    with (root / "frames.jsonl").open() as stream:
        r = [
            (v["received"], v["time"], v["sim_s"], *v["observed"])
            for v in map(json.loads, stream)
        ]
    frames = np.asarray(r)
    if not np.allclose(
        frames[:, 0], frames[:, 1], rtol=0, atol=1.0e-6
    ) or not np.allclose(
        frames[:, 0] - frames[0, 0], frames[:, 2], rtol=0, atol=0.00051
    ):
        raise ValueError("Нужна монотонная шкала веб-камеры ноутбука")
    cue = meta["cue"]
    cam = frames[:, 0] - cue
    virtual = np.genfromtxt(root / "forearm.csv", names=True, delimiter=",")
    gyro = np.loadtxt(phone / "gyroscope.csv", skiprows=1, delimiter=",")
    times = json.loads((phone / "phyphox.json").read_text())["events"]
    event = [e for e in times if e["event"] == "START"][-1]
    tp = gyro[:, 0] - event["experimentTime"] - cue
    low, high = meta["sent"], meta["confirmed"]
    if high < low:
        raise ValueError("Неверная граница начала")
    mid = (low + high) / 2
    tv = virtual["time_s"] + cam[0]
    sr = cfg["config"]["profile"]["fs"]
    count = meta["cycles"]
    report = {
        "camera_fps": (len(cam) - 1) / (cam[-1] - cam[0]),
        "screen": screen,
        "original_screen": meta.get("screen", "camera"),
        "command_interval_ms": (high - low) * 1000,
        "max_clock_bracket_halfwidth_ms": (high - low) * 500,
        "method": "integrate calibrated forearm wy vs phone wz, no lag correction",
        "scale_deg": 90,
        "external_validated": False,
        "cycles": [],
    }
    fig = Figure(figsize=(11, 3.15 * count + 1.1), layout="constrained")
    axes = fig.subplots(count, 1, squeeze=False)[:, 0]
    table = []
    for j, axis in enumerate(axes):
        start = j * 12
        limit = min(cam[-1], tv[-1], tp[-1] + low)
        duration = 12 if limit >= start + 12 else 6 if limit >= start + 6 else 0
        data = {
            "cycle": j + 1,
            "available_s": max(0, min(12, limit - start)),
            "assessed_s": duration,
            "complete": duration == 12,
        }
        report["cycles"].append(data)
        axis.set(xlim=(0, 12), ylabel="Изменение угла, °")
        axis.grid(alpha=0.22)
        if duration < 12:
            axis.axvspan(duration, 12, color="#eceff2")
        if not duration:
            axis.set_title(f"Попытка {j + 1}    •    Менее 6 с, недостаточно данных")
            continue
        take = (cam >= start) & (cam < start + duration)
        data["frames"] = int(take.sum())
        data["observed"] = frames[take, 3:].sum(0).astype(int).tolist()
        try:
            at, virt, ref = compare(
                tv,
                virtual["calibrated_wy"],
                tp + mid,
                gyro[:, 3],
                sign,
                start,
                duration,
                sr,
            )
            ends = [
                score(virt, relative(tp + s, gyro[:, 3] * sign, at))["rmse_deg"]
                for s in (low, high)
            ]
        except ValueError as exc:
            data["excluded"] = str(exc)
            axis.set_title(f"Попытка {j + 1}    •    {exc}")
            continue
        data["excluded"] = quality(virt, ref, data["complete"], data["observed"][1])
        data["metrics"] = score(virt, ref)
        data["original_metrics"] = score(virt, baseline * sign * ref)
        if data["excluded"]:
            for key in ("metrics", "original_metrics"):
                data[key]["passes_9deg"] = None
        data["rmse_at_start_bounds_deg"] = ends
        data["peak_deg"] = {
            "model": float(np.degrees(virt.max())),
            "phone": float(np.degrees(ref.max())),
        }
        table.append(
            np.column_stack(
                (
                    np.full(len(at), j + 1),
                    at - start,
                    np.degrees(virt),
                    np.degrees(ref),
                    np.degrees(virt - ref),
                )
            )
        )
        axis.plot(
            at - start,
            np.degrees(virt),
            label="Виртуальный гироскоп предплечья",
            color="#137577",
            lw=2,
        )
        axis.plot(
            at - start,
            np.degrees(ref),
            label="Гироскоп телефона",
            color="#cd5115",
            lw=2,
        )
        name = (
            "полный цикл"
            if duration == 12
            else "только подъём и удержание, цикл не завершён"
        )
        axis.set_title(
            f"Попытка {j + 1}   •   {data['excluded'] or name}   •   {data['metrics']['accuracy']:.2f}%   •   RMSE {data['metrics']['rmse_deg']:.2f}°"
        )
    if not table:
        raise ValueError("Нет полных фаз для анализа")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[-1].set_xlabel("Время от начала попытки, с")
    fig.suptitle(
        f"MotionLab   /   Проверка осей гироскопов     •     камера {report['camera_fps']:.1f} кадр/с     •     полуширина интервала старта {(high - low) * 500:.0f} мс"
    )
    prefix = "paired-" + screen
    fig.savefig(root / (prefix + ".png"), dpi=135)
    np.savetxt(
        root / (prefix + ".csv"),
        np.vstack(table),
        delimiter=",",
        comments="",
        header="cycle,elapsed_s,model_deg,phone_deg,error_deg",
    )
    (root / (prefix + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--screen", choices=("person", "camera"))
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder, args.screen), indent=2))
