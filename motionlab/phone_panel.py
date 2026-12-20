"""Приём Phyphox независим от состояния проигрывателя и видеопотока."""

from collections import deque
from threading import Event

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .phyphox import Phone, receive
from .session import folder

LABELS = {"accelerometer": "Ускорение с g, м/с²", "gyroscope": "Гироскоп, рад/с"}


class Receiver(C.QThread):
    updated = C.Signal(object)
    failed = C.Signal(str)

    def __init__(self, phone, root):
        super().__init__()
        self.phone = phone
        self.root = root
        self.stop = Event()
        self.commands = deque(maxlen=1)

    def run(self):
        try:
            receive(self.phone, self.root, self.stop, self.updated.emit, self.commands)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
        ) as exc:
            self.failed.emit(str(exc))


class PhonePanel(W.QWidget):
    def __init__(self):
        super().__init__()
        self.worker = None
        self.history = {}
        self.current = None
        self.pending = None
        self.error = ""
        layout = W.QVBoxLayout(self)
        self.address = W.QLineEdit()
        self.address.setPlaceholderText("http://192.168.1.23:8080")
        self.connect_button = W.QPushButton("Подключить")
        self.begin = W.QPushButton("Старт на телефоне")
        self.end = W.QPushButton("Стоп на телефоне")
        self.disconnect_button = W.QPushButton("Отключить")
        self.sensor = W.QComboBox()
        self.status = W.QLabel()
        self.status.setTextFormat(C.Qt.PlainText)
        self.status.setWordWrap(True)
        self.info = W.QLabel()
        self.info.setWordWrap(True)
        self.graph = pg.PlotWidget(background="#101d2c")
        self.graph.showGrid(x=True, y=True, alpha=0.16)
        self.graph.addLegend()
        self.graph.setLabel("bottom", "Время Phyphox, с")
        self.lines = [
            self.graph.plot(pen=pg.mkPen(color, width=2), name=axis)
            for color, axis in zip(
                ("#ffb673", "#36dac4", "#b4a1fe"), "XYZ", strict=True
            )
        ]
        row = W.QHBoxLayout()
        for w in (
            W.QLabel("Адрес"),
            self.address,
            self.connect_button,
            self.disconnect_button,
        ):
            row.addWidget(w)
        layout.addLayout(row)
        row = W.QHBoxLayout()
        for w in (self.sensor, self.begin, self.end):
            row.addWidget(w)
        row.addStretch()
        self.paired = W.QPushButton("Два подъёма • совпадение %")
        row.addWidget(self.paired)
        layout.addLayout(row)
        layout.addWidget(self.status)
        layout.addWidget(self.graph, 1)
        layout.addWidget(self.info)
        self.address.returnPressed.connect(self.connect_phone)
        self.connect_button.clicked.connect(self.connect_phone)
        self.begin.clicked.connect(lambda: self.command("start"))
        self.end.clicked.connect(lambda: self.command("stop"))
        self.disconnect_button.clicked.connect(self.shutdown)
        self.sensor.currentIndexChanged.connect(self.draw)
        self.reset_controls()
        self.status.setText(
            "Откройте в Phyphox гироскоп, ускорение с g или оба датчика. В меню ⋮ разрешите удалённый доступ."
        )
        self.info.setText(
            "При подключении буфер последнего запуска и новые данные сохраняются в runs. Используйте личную сеть."
        )

    def reset_controls(self):
        self.address.setEnabled(True)
        self.connect_button.setEnabled(True)
        for button in (self.disconnect_button, self.begin, self.end):
            button.setEnabled(False)

    def connect_phone(self):
        if not self.connect_button.isEnabled():
            return
        try:
            phone = Phone(self.address.text())
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.error = ""
        self.history.clear()
        self.current = None
        self.pending = None
        self.sensor.clear()
        for line in self.lines:
            line.clear()
        self.status.setText("Подключение к Phyphox…")
        self.info.clear()
        self.address.setEnabled(False)
        self.connect_button.setEnabled(False)
        self.disconnect_button.setEnabled(True)
        self.worker = Receiver(phone, folder())
        self.worker.updated.connect(self.accept)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    @C.Slot(str)
    def failed(self, reason):
        self.error = reason

    def command(self, cmd):
        if self.worker and self.worker.isRunning() and not self.pending:
            self.pending = cmd
            self.begin.setEnabled(False)
            self.end.setEnabled(False)
            self.disconnect_button.setEnabled(False)
            self.worker.commands.append(cmd)
            self.status.setText("Ожидание подтверждения от Phyphox…")

    def shutdown(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop.set()
            self.disconnect_button.setEnabled(False)
            self.begin.setEnabled(False)
            self.end.setEnabled(False)
            self.status.setText("Завершение приёма…")
            return True
        return False

    @C.Slot()
    def finished(self):
        self.reset_controls()
        note = ("Ошибка • " + self.error) if self.error else "Приём завершён"
        if self.current and self.current["measuring"]:
            note += " • Проверьте запись на телефоне, отключение не останавливает её"
        self.status.setText(note)
        if self.current:
            self.info.setText(f"Файлы • {self.current['root']}")

    @C.Slot(object)
    def accept(self, packet):
        if self.worker.stop.is_set():
            return
        changed = self.current is not None and self.current["root"] != packet["root"]
        if changed:
            self.history.clear()
            self.sensor.clear()
        self.current = packet
        for key, rows in packet["rows"].items():
            if key not in self.history:
                self.history[key] = deque(maxlen=1500)
                self.sensor.addItem(LABELS[key], key)
            self.history[key].extend(rows)
        measuring = packet["measuring"]
        if self.pending and (packet["command"] == self.pending or changed):
            self.pending = None
            self.disconnect_button.setEnabled(True)
        self.begin.setEnabled(not self.pending and not measuring)
        self.end.setEnabled(not self.pending and measuring)
        state = (
            "Идёт запись"
            if measuring
            else (
                "Остановлено • повтор в новую папку"
                if packet["started"]
                else "Готов к старту"
            )
        )
        self.status.setText(
            f"{packet['title']}  •  {state}  •  запрос {packet['rtt_ms']:.0f} мс  •  {packet['root']}"
        )
        self.draw()

    def draw(self):
        key = self.sensor.currentData()
        if not key or not self.current:
            return
        stats = self.current["stats"][key]
        rate = stats["rate_hz"]
        text = f"{rate:.2f} Гц" if rate is not None else "частота пока неизвестна"
        self.info.setText(
            f"{stats['samples']} отсч.  •  {text}  •  макс. интервал {stats['max_gap_s'] * 1000:.1f} мс  •  исключено {stats['invalid']}  •  С камерой не синхронизировано"
        )
        self.graph.setLabel("left", LABELS[key])
        data = np.asarray(self.history[key])
        for i, line in enumerate(self.lines):
            if len(data):
                line.setData(
                    data[:, 0],
                    data[:, i + 1],
                    connect=np.r_[np.diff(data[:, 0]) <= 0.05, False],
                )
            else:
                line.clear()
