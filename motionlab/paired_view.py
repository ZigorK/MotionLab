"""Итоги совместного опыта. Работает и с сохранённым отчётом без устройств."""

import json
import sys
from pathlib import Path

from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from . import camera
from .phyphox import Phone


def percent(value):
    return f"{value:.2f}".replace(".", ",") + " %"


def live_text(metrics):
    if not metrics:
        return "Жду подъёма • ориентир 90 %"
    return (
        f"Предварительно   {percent(metrics['accuracy'])}    ·    "
        f"RMSE {metrics['rmse_deg']:.1f}°    ·    за {metrics['seconds']:.1f} с"
    )


def cycle_text(row):
    metric = row.get("metrics")
    excluded = row.get("excluded")
    if not metric:
        return "—", excluded or "Мало данных", "#bbc8d5"
    value = percent(metric["accuracy"])
    if excluded or not row["complete"] or metric["passes_9deg"] is None:
        return value, (excluded or "Неполный цикл") + " • без зачёта", "#ffcb75"
    if metric["passes_9deg"]:
        return value, "Порог 90 % пройден", "#54debf"
    return value, "Ниже 90 %", "#ff9588"


class ResultDialog(W.QDialog):
    def __init__(self, path, parent=None):
        super().__init__(parent)
        path = Path(path)
        report = json.loads(path.read_text())
        self.setWindowTitle("MotionLab  •  Совместный опыт")
        self.setStyleSheet("""
            QWidget { background:#102032; color:#e4edf5; font-size:14px; }
            QPushButton { background:#1b5867; padding:8px 18px; border-radius:5px; }
            QPushButton:hover { background:#19786f; }
            """)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        title = W.QLabel("Совпадение угла поворота   /   Предплечье и телефон")
        title.setStyleSheet("font-size:21px;font-weight:bold")
        layout.addWidget(title)
        side = "к себе" if report["screen"] == "person" else "к камере"
        info = W.QLabel(
            f"Экран {side}    •    {report['camera_fps']:.1f} кадр/с    •    "
            f"Старт ±{report['max_clock_bracket_halfwidth_ms']:.0f} мс    •    "
            "Масштаб 90°    •    Порог RMSE ≤ 9°"
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        grid = W.QGridLayout()
        layout.addLayout(grid)
        for i, row in enumerate(report["cycles"]):
            value, status, color = cycle_text(row)
            error = visibility = "—"
            if "metrics" in row:
                error = f"RMSE {row['metrics']['rmse_deg']:.2f}°"
                visibility = f"Локоть {row['observed'][1]}/{row['frames']} кадров"
            for j, text in enumerate(
                (
                    f"Цикл {row['cycle']}   ·   {row['assessed_s']} с",
                    value,
                    error,
                    status,
                    visibility,
                )
            ):
                label = W.QLabel(text)
                label.setTextFormat(C.Qt.PlainText)
                if j == 1:
                    label.setStyleSheet(
                        f"font-size:25px;font-weight:bold;color:{color}"
                    )
                elif j == 3:
                    label.setStyleSheet(f"color:{color}")
                    label.setWordWrap(True)
                grid.addWidget(label, i, j)
        self.image = G.QPixmap(str(path.with_suffix(".png")))
        self.graph = W.QLabel()
        self.graph.setAlignment(C.Qt.AlignCenter)
        self.graph.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        layout.addWidget(self.graph, 1)
        note = W.QLabel(
            "Сравнение интегралов гироскопов за каждый цикл. Внешняя точность всей системы не подтверждена."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        row = W.QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(W.QLabel(path.parent.name))
        row.addStretch()
        for text, action in (
            (
                "Открыть папку",
                lambda: G.QDesktopServices.openUrl(
                    C.QUrl.fromLocalFile(str(path.resolve().parent))
                ),
            ),
            ("Закрыть", self.accept),
        ):
            btn = W.QPushButton(text)
            btn.clicked.connect(action)
            row.addWidget(btn)
        self.resize(990, 780)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.image.isNull():
            self.graph.setPixmap(
                self.image.scaled(
                    self.graph.size(), C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation
                )
            )
        else:
            self.graph.setText("График PNG отсутствует")


def open_result(parent, root):
    files = sorted(Path(root).glob("paired-*.json"))
    if not files:
        return False
    if len(files) > 1:
        name, ok = W.QInputDialog.getItem(
            parent,
            "Ориентация при записи",
            "Куда был направлен экран?",
            ["К себе", "К камере"],
            0,
            False,
        )
        if not ok:
            return True
        path = Path(root) / (
            "paired-person.json" if name == "К себе" else "paired-camera.json"
        )
    else:
        path = files[0]
    try:
        ResultDialog(path, parent).exec()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        W.QMessageBox.warning(parent, "Не удалось открыть отчёт", str(exc))
    return True


def launch_dialog(parent):
    panel = parent.phone
    if any(w and w.isRunning() for w in (parent.worker, panel.worker)):
        W.QMessageBox.information(
            parent,
            "Совместный опыт",
            "Остановите текущий опыт и отключите приём Phyphox. Отдельное окно подключится самостоятельно.",
        )
        return
    dialog = W.QDialog(parent)
    dialog.setWindowTitle("Два подъёма правой руки")
    form = W.QFormLayout(dialog)
    instructions = W.QLabel(
        "Откройте в Phyphox акселерометр с g и гироскоп в одном опыте. Остановите измерение и разрешите удалённый доступ. Окно опыта запустит камеру и оба датчика. Сохраняются координаты и измерения без видео и звука."
    )
    instructions.setWordWrap(True)
    form.addRow(instructions)
    address = W.QLineEdit(panel.address.text())
    address.setPlaceholderText("http://192.168.1.23:8080")
    device = W.QComboBox()
    for path, name in camera.devices().items():
        device.addItem(f"{path}  ·  {name}", path)
        if path == parent.source.currentText():
            device.setCurrentIndex(device.count() - 1)
    screen = W.QComboBox()
    screen.addItem("Выберите направление")
    screen.addItem("К себе", "person")
    screen.addItem("К ноутбуку", "camera")
    fixed = W.QCheckBox("Отключить переменную частоту на время опыта")
    form.addRow("Адрес Phyphox", address)
    form.addRow("Камера", device)
    form.addRow("Экран телефона", screen)
    form.addRow(fixed)
    error = W.QLabel()
    error.setWordWrap(True)
    error.setStyleSheet("color:#ffcb75")
    form.addRow(error)
    start = W.QPushButton("Начать с подсказками")
    form.addRow(start)

    def launch():
        try:
            phone = Phone(address.text())
            if not device.currentData() or not screen.currentData():
                raise ValueError("Нужны камера V4L2 и направление экрана")
            args = [
                "-m",
                "motionlab.paired_capture",
                f"http://{phone.host}:{phone.port}",
                device.currentData(),
                "--screen",
                screen.currentData(),
            ]
            if fixed.isChecked():
                args.append("--fixed-fps")
            ok, _ = C.QProcess.startDetached(sys.executable, args)
            if not ok:
                raise OSError("Не удалось запустить окно опыта")
            panel.address.setText(address.text())
            dialog.accept()
        except (ValueError, OSError) as exc:
            error.setText(str(exc))

    start.clicked.connect(launch)
    dialog.resize(510, 310)
    dialog.exec()
