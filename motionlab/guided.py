"""Четыре подъёма руки или сгибания локтя с подсказками и анализом записи."""

import argparse
import json
import math
import sys
from pathlib import Path
from time import monotonic

import numpy as np

from .lift import PoseCheck, evaluate_cycle
from .retarget import joint_targets
from .validation import tracking


def cue(t, exercise="lift"):
    if t < 7:
        return f"Рука внизу • начало через {math.ceil(7 - t)} с"
    if t >= 39:
        return "Готово • рука внизу"
    i, x = divmod(t - 7, 8)
    if x < 3:
        phase = (
            "Согни правый локоть чуть больше 90°"
            if exercise == "curl"
            else "Поднимай прямую руку в сторону до горизонтали"
        )
    elif x < 4:
        phase = "Держи"
    elif x < 7:
        phase = (
            "Разогни локоть, опусти кисть"
            if exercise == "curl"
            else "Медленно опускай прямую руку"
        )
    else:
        phase = "Рука внизу"
    return f"{1 + int(i)} / 4     {phase}"


def analyze(root, start, exercise="lift"):
    from matplotlib.figure import Figure

    from .session import encode

    root = Path(root)
    with (root / "frames.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    if len(rows) < 2:
        raise ValueError("Нет записи")
    received = np.array([v["received"] for v in rows])
    t = received - start

    def interval(low, high):
        return tracking([row for row, u in zip(rows, t) if low <= u < high])

    report = {
        "exercise": exercise,
        "first_cue_monotonic": start,
        "all_frames": len(rows),
        "received_fps": (len(rows) - 1) / (received[-1] - received[0]),
        "processing_ms_median_p95": np.percentile(
            [(r["processed"] - r["received"]) * 1000 for r in rows], [50, 95]
        ),
        "test": interval(0, 32),
        "cycles": [interval(i, i + 8) for i in range(0, 32, 8)],
    }
    if "reprocess_s" in rows[0]:
        report["timing_source"] = "original capture"
        report["reprocess_ms_median_p95"] = np.percentile(
            [r["reprocess_s"] * 1000 for r in rows], [50, 95]
        )
    attempts = []
    if exercise == "lift":
        attempts = [
            evaluate_cycle(
                [row for row, u in zip(rows, t) if i <= u < i + 8], start + i
            )
            for i in range(0, 32, 8)
        ]
        report["lifts"] = attempts
        report["confirmed_lifts"] = sum(a["status"] == "confirmed" for a in attempts)
    elif exercise == "curl":
        from .curl import export

        report["curl_count"] = 0
        if report["test"]["frames"]:
            stats = export(root, rows, start)
            report["curl_count"] = len(stats["repetitions"])
    else:
        raise ValueError("Неизвестное упражнение")
    (root / "guided.json").write_text(encode(report))
    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(4, 1, sharex=True)
    target = np.degrees([joint_targets(r) for r in rows])
    actual = np.degrees([r["actual"] for r in rows])
    for j, title in enumerate(["Плечо, °", "Локоть, °", "Кисть, °"]):
        axes[j].plot(t, target[:, j], color="#087e80", label="Цель по видео", lw=1.6)
        axes[j].plot(t, actual[:, j], color="#c45422", label="Модель", lw=1.1)
        axes[j].set_ylabel(title)
    axes[0].legend(ncol=2, loc="upper right")
    axes[3].plot(
        t,
        [100 * r["tip_error"] if r["tip_error"] is not None else np.nan for r in rows],
        color="#334f80",
    )
    axes[3].set_ylabel("Ошибка слежения\nконца кисти, см")
    axes[3].set_xlabel("Время от первой команды, с")
    for ax in axes:
        ax.grid(alpha=0.22)
        for i in (0, 16):
            ax.axvspan(i, i + 8, color="#086b77", alpha=0.06)
        ax.set_xlim(min(0, t.min()), max(32, t.max()))
    names = {
        "confirmed": "Подтверждён",
        "insufficient": "Мало данных",
        "unconfirmed": "Не подтверждён",
    }
    for i, attempt in enumerate(attempts):
        axes[0].text(
            8 * i + 4,
            1.04,
            f"{i + 1} · {names[attempt['status']]}",
            ha="center",
            transform=axes[0].get_xaxis_transform(),
            fontsize=9,
        )
    title = (
        "Подъём прямой руки"
        if exercise == "lift"
        else f"Сгибаний по проекции {report['curl_count']}"
    )
    fig.suptitle(f"MotionLab   /   {title}    •    Разрывы цели означают пропуски")
    fig.savefig(root / "guided.png", dpi=140)
    return report


def banner(exercise):
    """Статичный образец позы в верхней точке, вид со стороны задней камеры."""
    from PySide6 import QtCore as C
    from PySide6 import QtGui as G
    from PySide6 import QtWidgets as W

    box = W.QWidget()
    box.setStyleSheet("background:#125456; color:white")
    layout = W.QHBoxLayout(box)
    icon = W.QLabel()
    pix = G.QPixmap(148, 100)
    pix.fill(C.Qt.transparent)
    p = G.QPainter(pix)
    p.setRenderHint(G.QPainter.Antialiasing)
    p.setPen(G.QPen(G.QColor("#afdad4"), 5))
    p.drawEllipse(89, 4, 22, 22)
    for line in [
        (100, 26, 100, 75),
        (82, 32, 118, 32),
        (118, 32, 126, 77),
        (100, 75, 85, 96),
        (100, 75, 115, 96),
    ]:
        p.drawLine(*line)
    elbow, hand = ((77, 67), (44, 55)) if exercise == "curl" else ((47, 32), (14, 32))
    p.setPen(G.QPen(G.QColor("#ffcc72"), 6))
    p.drawLine(82, 32, *elbow)
    p.drawLine(*elbow, *hand)
    p.setPen(G.QPen(G.QColor("white"), 10, C.Qt.SolidLine, C.Qt.RoundCap))
    for point in [(82, 32), elbow, hand]:
        p.drawPoint(*point)
    p.end()
    icon.setPixmap(pix)
    layout.addWidget(icon)
    text = W.QVBoxLayout()
    layout.addLayout(text, 1)
    label = W.QLabel("Подключаю камеру…")
    hint = W.QLabel("Лицом к камере • как на рисунке • правая рука")
    for widget, size in ((label, 28), (hint, 19)):
        widget.setAlignment(C.Qt.AlignCenter)
        widget.setWordWrap(True)
        widget.setStyleSheet(f"font-size:{size}px;font-weight:bold")
        text.addWidget(widget)
    return box, label, hint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exercise",
        choices=["lift", "curl"],
        default="lift",
        help="lift — подъём в сторону, curl — сгибание локтя",
    )
    parser.add_argument(
        "--check-pose",
        action="store_true",
        help="Проверить видимость прямой руки до отсчёта",
    )
    parser.add_argument(
        "--planar-check",
        action="store_true",
        help="Проверять стабильность длин проекций в плоском опыте",
    )
    parser.add_argument(
        "--control",
        choices=("position", "predict", "smooth"),
        default="position",
        help="Потоковое управление приводами",
    )
    args = parser.parse_args()
    exercise = args.exercise
    if args.check_pose and exercise != "lift":
        parser.error("--check-pose применяется к подъёму прямой руки")
    probe = PoseCheck() if args.check_pose else None
    from .gui import DIRECT, C, W, Window

    app = W.QApplication(sys.argv[:1])
    w = Window()
    w.scene.setCurrentIndex(6)
    w.controls.setCurrentIndex(2)
    w.source.setCurrentText(DIRECT)
    w.planar_check.setChecked(args.planar_check)
    w.control.setCurrentIndex({"position": 0, "predict": 1, "smooth": 3}[args.control])
    w.preview.setChecked(False)
    w.record.setChecked(False)
    w.exercise.setCurrentIndex(int(exercise == "curl"))
    box, label, hint = banner(exercise)
    w.centralWidget().layout().insertWidget(0, box)
    if probe:
        w.pose_displayed.connect(probe.observe)
    w.showMaximized()
    w.launch()
    for part in (w.controls, w.tabs, w.axis, w.angle, w.start, w.pause):
        part.hide()
    start = None
    first = monotonic()

    def check():
        nonlocal start
        now = monotonic()
        if w.worker is None or not w.worker.isRunning():
            timer.stop()
            w.close()
            return
        if start is None and probe:
            label.setText(
                "Проба • опусти руку"
                if probe.raised
                else "Проба • подними прямую правую руку в сторону"
            )
            hint.setText(probe.feedback)
            if probe.ready:
                start = now
        elif start is None:
            label.setText("Встань в кадр • правую руку чуть отведи от тела")
            if (
                sum(all(map(math.isfinite, x[1:4])) for x in list(w.targets)[-30:])
                >= 10
            ):
                start = now
        if start is not None:
            label.setText(cue(now - start, exercise))
            if w.targets:
                q = w.targets[-1]
                if not math.isfinite(q[1]):
                    hint.setText(
                        "Рука потеряна • проверь, что плечо, локоть и кисть в кадре"
                    )
                else:
                    angle = -math.degrees(q[1])
                    elbow = abs(math.degrees(q[2]))
                    if not math.isfinite(elbow):
                        prompt = "Проверь видимость запястья"
                    elif not math.isfinite(q[3]):
                        prompt = "Кисть не отслеживается"
                    elif exercise == "curl":
                        prompt = "Локоть у корпуса • кисть в сторону"
                    else:
                        prompt = (
                            "Выпрями локоть"
                            if elbow > 25
                            else "Правая рука прямая • цель как на рисунке"
                        )
                    text = f"{prompt}    •    Подъём ≈ {angle:.0f}°"
                    if math.isfinite(elbow):
                        text += f"    •    Сгибание локтя ≈ {elbow:.0f}°"
                    hint.setText(text)
        if (start is None and now - first > 48) or (
            start is not None and now - start >= 42
        ):
            w.stop()

    timer = C.QTimer()
    timer.timeout.connect(check)
    timer.start(100)
    app.exec()
    if w.last_root and start is not None:
        report = analyze(w.last_root, start + 7, exercise)
        print(w.last_root, report["test"])
        if exercise == "curl":
            print("Сгибаний по проекции", report["curl_count"])
        else:
            print("Подтверждено подъёмов", report["confirmed_lifts"], "из 4")
    elif w.last_root and probe:
        print(
            w.last_root,
            "Пробная поза не подтверждена, отсчёт не начался.",
            probe.feedback,
        )
    else:
        print(w.statusBar().currentMessage())


if __name__ == "__main__":
    main()
