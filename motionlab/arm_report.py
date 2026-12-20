"""Общий текст для настольного интерфейса и автономного отчёта HTML."""

import json
from html import escape
from pathlib import Path

import numpy as np

from .arm_results import JOINTS, PARTS, SEGMENTS, STAGES, analyze
from .dsp import spectrum
from .experiments import AXES

JOINT_HEADERS = [
    "Сустав",
    "Кадры",
    "Принято, %",
    "RMSE, °",
    "MAE, °",
    "Макс., °",
    "NRMSE",
    "Совп., %",
    "Лаг, мс",
    "Критерий",
]
IMU_HEADERS = [
    "Сегмент",
    "Ось",
    "Ед.",
    "Этап",
    "MAE",
    "RMSE",
    "Макс.",
    "Масштаб",
    "NRMSE",
    "Совп., %",
    "Критерий",
]
MODES = {
    "kinematic": "Кинематика",
    "position": "Позиционные приводы",
    "predict": "Прогноз",
    "offline": "Офлайн",
    "smooth": "Плавный момент",
}
HELP = "MAE — средний модуль ошибки, RMSE — среднеквадратичная ошибка. NRMSE = RMSE / масштаб. Совпадение = max(0, 100 × (1 − NRMSE)). Порог 90 % проверяется до округления. Для постоянной цели сравниваем максимум ошибки с допуском. Прочерк означает, что показатель не определён."
LAG = "Лаг оценивается по скоростям при непрерывной записи и устойчивой корреляции. Это задержка модели относительно команд, без задержки экспозиции. Время кривых не сдвинуто."


def num(v):
    if v is None or not np.isfinite(v):
        return "—"
    return (f"{v:.2f}" if abs(v) >= 0.1 else f"{v:.3g}").replace(".", ",")


def verdict(m):
    if m.get("passed") is None:
        return "—"
    status = "да" if m["passed"] else "нет"
    return (
        "≥90% " if m["accuracy"] is not None else "≤" + num(m["tolerance"]) + " "
    ) + status


def joint_rows(r):
    for name, row in zip(JOINTS, r["joints"], strict=True):
        m = row["metrics"]
        yield [
            name,
            f"{row['tracked']}/{r['frames']}",
            num(row["coverage"]),
            *[num(m.get(k)) for k in ("rmse", "mae", "maximum", "nrmse", "accuracy")],
            num(row["lag_ms"]),
            verdict(m),
        ]


def imu_rows(r):
    for part, name in zip(PARTS, SEGMENTS, strict=True):
        stages = r["imu"].get(part, {}).get("metrics", {})
        if not stages:
            continue
        for i, axis in enumerate(AXES):
            for key, stage in STAGES.items():
                m = stages[key][axis]
                yield [
                    name,
                    axis,
                    "м/с²" if i < 3 else "рад/с",
                    stage,
                    *[
                        num(m[k])
                        for k in (
                            "mae",
                            "rmse",
                            "maximum",
                            "scale",
                            "nrmse",
                            "accuracy",
                        )
                    ],
                    verdict(m),
                ]


def heading(r):
    fps = " · " + num(r["fps"]) + " кадр/с" if "fps" in r else ""
    return f"{r['source']}  ·  {r['run']}  ·  {MODES[r['control']]}  ·  {num(r['duration_s'])} с  ·  {r['frames']} кадров{fps}"


def tip_text(r):
    m = r["tip_cm"]
    if not m:
        return "Конец кисти • нет кадров с тремя целями"
    return f"Конец кисти  ·  RMSE {num(m['rmse'])} см   MAE {num(m['mae'])} см   Макс. {num(m['maximum'])} см   ·   {r['tip_frames']}/{r['frames']} кадров"


def protocol_text(r):
    p = r["protocol"]
    label = (
        "Архив • шкалы назначены после записи"
        if r["retrospective"]
        else "Шкалы заданы до старта"
    )
    return (
        f"{label} • {num(p['angle_deg'])}° / {num(p['accel'])} м/с² / {num(p['gyro'])} рад/с. "
        f"Допуски удержания {num(p['angle_tol_deg'])}° / {num(p['accel_tol'])} м/с² / {num(p['gyro_tol'])} рад/с."
    )


def diagnostic_lines(r):
    d = r["diagnostics"]
    yield f"Интервалы >1,8 медианы: {d['gaps']} · наибольший {num(d['max_dt_ms'])} мс. Это признак нерегулярности, точное число потерянных кадров неизвестно."
    yield f"Предупреждения о проекции: {d['projection']} кадров. Причина потери точек указана в {d['missing']} кадрах. Одна камера не различает надёжно перекрытие и движение в глубину."
    for j, name in enumerate(JOINTS):
        yield (
            f"{name} · восстановлений {d['restored'][j]} · скачков >30° за кадр {d['jumps'][j]} · "
            f"из них >180° {d['branch'][j]} · кадров на пределе угла {d['at_limit'][j]} · момента {d['torque_limit'][j]}"
        )
    for part, name in zip(PARTS, SEGMENTS, strict=True):
        peak = d["peaks"].get(part)
        if peak is None:
            continue
        line = f"{name} · пик |f| {num(peak['norm'])} м/с² в {peak['time_s']:.3f} с"
        if peak["beyond"] is not None:
            line += " · вне диапазона по осям " + "/".join(map(str, peak["beyond"]))
        if r.get("clipping"):
            line += " · ограничено до RC " + "/".join(
                map(str, r["clipping"]["before_rc"][part])
            )
        yield line
    if d["peaks"]:
        yield "Порядок осей ax / ay / az / ωx / ωy / ωz. Выход идеала за диапазон и реальное ограничение входа до фильтра считаются отдельно. Совпадение по времени не устанавливает причину."
    yield from r["warnings"]


def table(headers, rows):
    def line(values, tag):
        return (
            "<tr>"
            + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)
            + "</tr>"
        )

    return (
        "<table><thead>"
        + line(headers, "th")
        + "</thead><tbody>"
        + "".join(line(row, "td") for row in rows)
        + "</tbody></table>"
    )


def chart(t, ys, unit="с"):
    vals = np.concatenate(ys)
    if not np.isfinite(vals).any() or len(t) < 2 or t[-1] <= t[0]:
        return "<p>Недостаточно данных</p>"
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    x = 50 + (t - t[0]) * 900 / (t[-1] - t[0])
    out = [
        '<svg viewBox="0 0 980 158" width="100%"><path d="M50 10V130H950" stroke="#bccbd8" fill="none"/>',
        f'<text x="0" y="18">{hi:.3g}</text><text x="0" y="132">{lo:.3g}</text><text x="50" y="151">{t[0]:.2f} {unit}</text><text x="910" y="151">{t[-1]:.2f} {unit}</text>',
    ]
    for y, c in zip(ys, ["#116566", "#c55119", "#8345ad", "#215ab8"]):
        # Для плотных непрерывных сигналов сохраняем экстремумы в каждом столбце.
        xx = x
        if len(y) > 1800 and np.isfinite(y).all():
            size = int(np.ceil(len(y) / 900))
            blocks = y[: len(y) // size * size].reshape(-1, size)
            base = np.arange(len(blocks)) * size
            take = np.unique(
                np.r_[
                    0,
                    base + blocks.argmin(1),
                    base + blocks.argmax(1),
                    np.arange(blocks.size, len(y)),
                    len(y) - 1,
                ]
            )
            xx, y = x[take], y[take]
        z = 130 - 116 * (y - lo) / max(hi - lo, 1e-8)
        d = []
        move = True
        for a, b in zip(xx, z, strict=True):
            if np.isfinite(b):
                d.append(f"{'M' if move else 'L'}{a:.2f},{b:.2f}")
                move = False
            else:
                move = True
        out.append(
            f'<path d="{" ".join(d)}" stroke="{c}" stroke-width="1.6" fill="none"/>'
        )
    return "".join(out) + "</svg>"


def channels(result):
    r = result.report
    if not result.signals:
        return
    yield "<h3>Графики по осям</h3><p>Раскройте нужный канал. Идеал показан в моменты измерений. Для плотных графиков сохранены минимумы и максимумы блоков. В расчётах участвуют все отсчёты.</p>"
    for part, name in zip(PARTS, SEGMENTS, strict=True):
        if part not in result.signals:
            continue
        d = result.signals[part]
        t = d["time"]
        for i, axis in enumerate(AXES):
            unit = "м/с²" if i < 3 else "рад/с"
            yield f"<details><summary><b>{name} · {axis} · {unit}</b></summary>"
            values = [d[k][:, i] for k in STAGES]
            legend = '<span style="color:#116566">Измерение</span> · <span style="color:#c55119">Калибровка</span> · <span style="color:#8345ad">Фильтр</span>'
            if "reference" in d:
                values.append(d["reference"][:, i])
                legend += ' · <span style="color:#215ab8">MuJoCo</span>'
            yield legend
            yield chart(t, values)
            if "reference" in d:
                yield "Отклонение от MuJoCo, " + unit
                yield chart(t, [v - values[-1] for v in values[:-1]])
            if r["imu"][part]["regular"] and len(t) >= 4:
                yield "Спектр амплитуд • без среднего, окно Ханна · " + unit
                spectra = [spectrum(v, r["fs"]) for v in values]
                yield chart(spectra[0][0], [s[1] for s in spectra], "Гц")
            if "code" in d:
                yield "Цифровой код"
                yield chart(t, [d["code"][:, i]])
            else:
                yield "<p>Код недоступен для этой записи.</p>"
            if "voltage" in d:
                yield "После RC, В"
                yield chart(d["voltage_time"], [d["voltage"][:, i]])
            if "quant_V" in d:
                yield "Ошибка квантования, В"
                yield chart(t, [d["quant_V"][:, i]])
            yield "</details>"


def export(result):
    root, r, f = result.root, result.report, result.frames
    out = [
        """<!doctype html><html lang="ru"><meta charset="utf-8"><title>MotionLab • Движение руки</title>
<style>body{max-width:1120px;margin:3em auto;padding:0 2em;font:16px/1.5 sans-serif;color:#18324b}
h2{border-top:2px solid #188c87;padding-top:1em}table{width:100%;border-collapse:collapse;font-size:14px}
th,td{padding:6px;border-bottom:1px solid #dfe5ed;text-align:right}th{background:#124451;color:white}
tr:nth-child(even){background:#f1f5f8}svg{font-size:12px}summary{cursor:pointer}h3,svg,tr{break-inside:avoid}</style>
<h1>MotionLab · Результаты эксперимента</h1>""",
        escape(heading(r)),
        f"<p>{escape(protocol_text(r))}</p><p>{HELP}</p>",
        "<h2>1. От команд к движению модели</h2>",
        "Углы в градусах. Доля кадров с целью характеризует доступность наблюдений. "
        + LAG,
        table(JOINT_HEADERS, joint_rows(r)),
        tip_text(r),
    ]
    if r["control"] == "kinematic":
        out.append("<p>Предпросмотр без приводов. Динамика и IMU не оценивались.</p>")
    for j, name in enumerate(JOINTS):
        out.extend(
            [
                f'<h3>{name} · <span style="color:#116566">цель</span> и <span style="color:#c55119">факт</span>, °</h3>',
                chart(f["time"], [f["target"][:, j], f["actual"][:, j]]),
                "Ошибка угла, °",
                chart(f["time"], [f["error"][:, j]]),
            ]
        )
    out.extend(
        [
            "<h3>Ошибка положения конца кисти, см</h3>",
            chart(f["time"], [f["tip"]]),
            f"<h2>2. Виртуальные IMU относительно MuJoCo · {r['fs']} Гц</h2>",
            table(IMU_HEADERS, imu_rows(r))
            if any(v["metrics"] for v in r["imu"].values())
            else "Нет сопоставимых сигналов",
            *channels(result),
            "<h2>3. Независимые измерения</h2>",
            r["external"],
            "<p>" + r.get("external_note", "") + "</p>",
            "<h2>Диагностика</h2>",
            *["<p>" + escape(v) + "</p>" for v in diagnostic_lines(r)],
            table(
                ["Кадр с нуля", "Время, с", "События"],
                (
                    [e["frame"], f"{e['t']:.3f}", e["text"]]
                    for e in r["diagnostics"]["events"]
                ),
            ),
            "</html>",
        ]
    )
    for filename, content in [
        (
            "arm_report.json",
            json.dumps(r, ensure_ascii=False, allow_nan=False, indent=2),
        ),
        ("arm_report.html", "\n".join(out)),
    ]:
        temp = root / (filename + ".tmp")
        temp.write_text(content)
        temp.replace(root / filename)


def prepare(root):
    result = analyze(root)
    try:
        export(result)
    except OSError as exc:
        result.report["warnings"].append(f"Не удалось сохранить отчёт • {exc}")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    result = prepare(parser.parse_args().folder)
    print(
        heading(result.report),
        tip_text(result.report),
        result.report["external"],
        sep="\n",
    )
    print(result.root / "arm_report.html")
