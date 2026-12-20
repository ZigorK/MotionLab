"""Представление проверок приводов по готовому drives.json, без Qt."""

import json
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "drive_control.json"
TITLES = {
    "combined": "Три сустава",
    "noise": "Шум 1 пикс.",
    "gap": "Потеря 300 мс",
}
MODES = {"position": "Позиция", "predict": "Прогноз", "offline": "Офлайн"}
BODY = {"upper": "Плечо", "forearm": "Предплечье", "hand": "Кисть"}
ANGLES = {"shoulder": "Плечо", "elbow": "Локоть", "wrist": "Запястье"}


def series_name(key):
    if key.startswith("elbow-"):
        return "Локоть " + key.split("-")[1].replace(".", ",") + " Гц"
    return TITLES[key]


def channel_name(key):
    if key in ANGLES:
        return ANGLES[key]
    segment, axis = key.split("_")
    return BODY[segment] + "  " + axis.replace("w", "ω")


def score(m, digits=2):
    if m["accuracy"] is None:
        return "да" if m["passed"] else "нет"
    return f"{m['accuracy']:.{digits}f}".replace(".", ",")


def chart(report, path):
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    results = report["results"]
    keys = list(next(iter(results.values()))["position"]["channels"])
    width = len(results) * 3
    fig = Figure(figsize=(2.65 + width * 0.78, 10.6), facecolor="white")
    ax = fig.add_axes([0.02, 0.04, 0.96, 0.93])
    ax.set_xlim(-2.95, width)
    ax.set_ylim(len(keys) + 1.55, -4.05)
    ax.axis("off")
    dark = "#162e46"

    def label(x, y, s, **opts):
        ax.text(
            x,
            y,
            s,
            va="center",
            **{"ha": "center", "fontsize": 10, "color": dark, **opts},
        )

    title = (
        "Контрольные движения" if report["series"] == "control" else "Серия разработки"
    )
    label(
        -2.83,
        -3.45,
        "MotionLab    /    " + title,
        ha="left",
        weight="bold",
        fontsize=19,
    )
    label(
        -2.83,
        -2.61,
        "Синтетические точки, 30 кадр/с   •   Сравнение с аналитическим эталоном на интервале 2–6 с   •   Идеальные виртуальные IMU",
        ha="left",
        fontsize=11,
    )
    for i, (name, group) in enumerate(results.items()):
        x = 3 * i
        ax.add_patch(Rectangle((x + 0.03, -2), 2.94, 0.97, color=dark, lw=0))
        label(
            x + 1.5, -1.51, series_name(name), color="white", weight="bold", fontsize=11
        )
        for k, (mode, mode_name) in enumerate(MODES.items()):
            label(x + k + 0.5, -0.51, mode_name, fontsize=9)
            for j, key in enumerate(keys):
                m = group[mode]["channels"][key]
                absolute = m["accuracy"] is None
                if m["passed"]:
                    bg, fg = (
                        ("#e6edf6", "#425b76") if absolute else ("#c5ecdb", "#074b3f")
                    )
                else:
                    bg, fg = "#ffe2cf", "#872e09"
                ax.add_patch(
                    Rectangle((x + k + 0.01, j + 0.013), 0.98, 0.974, color=bg, lw=0)
                )
                label(
                    x + k + 0.5,
                    j + 0.5,
                    score(m),
                    color=fg,
                    weight="bold" if not absolute else "normal",
                )
        ax.axvline(x, color="white", lw=3)
    for j, key in enumerate(keys):
        if j in (3, 9, 15):
            ax.axhline(j, color=dark, lw=1.15)
        label(
            -2.81,
            j + 0.5,
            channel_name(key),
            ha="left",
            weight="bold" if key in ANGLES else "normal",
        )
    label(
        -2.8,
        len(keys) + 0.91,
        "Числа — соответствие в процентах, порог 90%. Для постоянных каналов «да» и «нет» показывают проверку абсолютного допуска. Оранжевый — критерий не выполнен.",
        ha="left",
        fontsize=10,
    )
    fig.savefig(path, dpi=135)


if __name__ == "__main__":
    chart(json.loads(BENCHMARK.read_text()), BENCHMARK.with_suffix(".png"))
