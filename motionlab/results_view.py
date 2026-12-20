"""Представление уже рассчитанных результатов. Чтение файлов выполняется в Worker."""

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from .arm_report import (
    HELP,
    IMU_HEADERS,
    JOINT_HEADERS,
    LAG,
    MODES,
    diagnostic_lines,
    heading,
    imu_rows,
    joint_rows,
    num,
    protocol_text,
    tip_text,
    verdict,
)
from .arm_results import JOINTS, PARTS, SEGMENTS, STAGES
from .dsp import spectrum
from .experiments import AXES
from .paired_view import open_result

COLORS = ["#ffb566", "#b4a1fe", "#43dec3", "#e6eef7"]
NEUTRAL = "#b1c8dc"


def label(text=""):
    w = W.QLabel(text)
    w.setWordWrap(True)
    w.setTextFormat(C.Qt.PlainText)
    return w


def button(text, slot):
    w = W.QPushButton(text)
    w.clicked.connect(slot)
    return w


def tabulate(table, headers, rows):
    rows = list(rows)
    table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
    table.verticalHeader().hide()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    table.horizontalHeader().setStretchLastSection(False)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            item = W.QTableWidgetItem(str(value))
            if j:
                item.setTextAlignment(C.Qt.AlignCenter)
            item.setToolTip(str(value))
            if (headers[j] in ("Критерий", "Совп., %")) and row[-1] != "—":
                item.setForeground(
                    G.QColor("#5ee5c9" if row[-1].endswith("да") else "#ffac86")
                )
            table.setItem(i, j, item)
    table.resizeColumnsToContents()
    table.horizontalHeader().setStretchLastSection(True)


def reset_plot(plot, title, unit="", x="Время, с"):
    plot.clear()
    plot.setTitle(title)
    plot.setLabel("left", unit)
    plot.setLabel("bottom", x)
    plot.enableAutoRange()


def curve(plot, t, y, name, color, dash=False):
    if not np.isfinite(y).any():
        return
    style = C.Qt.DashLine if dash else C.Qt.SolidLine
    plot.plot(
        t,
        y,
        connect="finite",
        pen=pg.mkPen(color, width=1.6, style=style),
        name=name,
        autoDownsample=len(y) > 5000,
        downsampleMethod="peak",
    )


class ArmWorkspace:
    def __init__(self, w, graph):
        self.w = w
        self.graph = graph
        self.result = None
        self.bar = W.QWidget()
        row = W.QHBoxLayout(self.bar)
        row.setContentsMargins(0, 0, 0, 0)
        self.segment = W.QComboBox()
        self.segment.addItems(SEGMENTS)
        self.segment.setCurrentIndex(w.segment.currentIndex())
        self.segment.currentIndexChanged.connect(w.segment.setCurrentIndex)
        w.segment.currentIndexChanged.connect(self.segment.setCurrentIndex)
        self.segment.currentIndexChanged.connect(self.channels)
        row.addWidget(W.QLabel("IMU"))
        row.addWidget(self.segment)
        row.addWidget(w.axis, 1)
        self.buttons = []
        for title, fn in [
            ("Открыть отчёт", lambda: self.visit("arm_report.html")),
            ("Открыть папку эксперимента", lambda: self.visit("")),
            ("Сравнение с телефоном", lambda: open_result(w, self.result.root)),
        ]:
            b = button(title, fn)
            self.buttons.append(b)
            row.addWidget(b)
        self.page = W.QWidget()
        layout = W.QVBoxLayout(self.page)
        layout.setContentsMargins(6, 5, 6, 5)
        self.head = label()
        self.head.setStyleSheet("font-size:16px; font-weight:bold; color:#70e1ce")
        layout.addWidget(self.head)
        self.joints = W.QTableWidget()
        self.joints.setMinimumHeight(122)
        self.joints.setMaximumHeight(150)
        self.joints.setToolTip(
            "Выберите строку для графика. Принято — доля кадров с командой, совпадение — точность модели относительно неё."
        )
        layout.addWidget(self.joints)
        self.tip = label()
        layout.addWidget(self.tip)
        sel = W.QHBoxLayout()
        self.joint = W.QComboBox()
        self.joint.addItems(JOINTS)
        self.joint.currentIndexChanged.connect(self.angles)
        self.joints.cellClicked.connect(lambda i, j: self.joint.setCurrentIndex(i))
        sel.addWidget(self.joint)
        self.show_tip = W.QCheckBox("Ошибка конца кисти, см")
        self.show_tip.toggled.connect(self.angles)
        sel.addWidget(self.show_tip)
        sel.addStretch()
        sel.addWidget(button("Как читать метрики", self.explain))
        sel.addWidget(
            button("К скачкам и пропускам", lambda: w.tabs.setCurrentWidget(self.diag))
        )
        layout.addLayout(sel)
        self.trajectory = graph("")
        self.difference = graph("")
        self.difference.setXLink(self.trajectory)
        split = W.QSplitter()
        split.addWidget(self.trajectory)
        split.addWidget(self.difference)
        layout.addWidget(split, 1)
        self.cursor = W.QSlider(C.Qt.Horizontal)
        self.cursor.valueChanged.connect(self.read_frame)
        self.cursor.setToolTip("Выберите кадр или щёлкните на графике")
        self.markers = []
        self.values = label()
        for g in (self.trajectory, self.difference):
            g.scene().sigMouseClicked.connect(lambda ev, plot=g: self.pick(plot, ev))
        timeline = W.QHBoxLayout()
        timeline.addWidget(self.cursor, 1)
        timeline.addWidget(button("Всё время", self.angles))
        layout.addLayout(timeline)
        layout.addWidget(self.values)
        w.table.cellDoubleClicked.connect(self.pick_imu)
        self.sensor_text = label()
        self.external = label()
        self.external.setStyleSheet("color:#ffcb84")
        layout.addWidget(self.sensor_text)
        layout.addWidget(self.external)
        self.diag = W.QWidget()
        vertical = W.QVBoxLayout(self.diag)
        self.notes = W.QTextBrowser()
        vertical.addWidget(self.notes, 2)
        vertical.addWidget(
            label(
                "События • выберите строку для просмотра участка графика. Нумерация кадров с нуля."
            )
        )
        self.events = W.QTableWidget()
        self.events.cellClicked.connect(self.focus_event)
        vertical.addWidget(self.events, 3)
        self.current = W.QWidget()
        vertical = W.QVBoxLayout(self.current)
        self.drive_label = label()
        vertical.addWidget(self.drive_label)
        self.drive_joint = W.QComboBox()
        self.drive_joint.addItems(JOINTS)
        self.drive_joint.currentIndexChanged.connect(self.drives)
        switch = W.QHBoxLayout()
        switch.addWidget(self.drive_joint, 1)
        self.compare_button = button("Сравнить 4 привода", self.compare)
        switch.addWidget(self.compare_button)
        vertical.addLayout(switch)
        self.command = graph("")
        self.torque = graph("")
        vertical.addWidget(self.command, 1)
        vertical.addWidget(self.torque, 1)
        self.torque.setXLink(self.command)
        w.drives.insertTab(0, self.current, "Текущий эксперимент")
        w.tabs.insertTab(0, self.page, "Результаты эксперимента")
        w.tabs.insertTab(1, self.diag, "Диагностика")
        self.clear()

    def visit(self, name):
        path = (self.result.root / name).resolve()
        if not path.exists() or not G.QDesktopServices.openUrl(
            C.QUrl.fromLocalFile(str(path))
        ):
            self.w.fail("Не удалось открыть " + str(path))

    def explain(self):
        W.QMessageBox.information(
            self.w,
            "Что сравнивается",
            "1. Цель — принятый угол. Факт — угол ограниченного шарнира MuJoCo на том же кадре. Ошибка = факт − цель. Доля кадров с целью не измеряет точность распознавания.\n\n"
            + HELP
            + "\n\n"
            + protocol_text(self.result.report)
            + "\n\n"
            + LAG
            + "\n\n2. IMU сравниваются с идеальными датчиками симуляции по времени измерения. Ошибка включает задержку.\n\n3. Проверка реального оборудования требует независимой синхронной записи.",
        )

    def clear(self):
        self.result = None
        self.w.top.show()
        self.w.table.setToolTip("")
        for g in (self.trajectory, self.difference):
            g.clear()
        self.markers = []
        self.events.setRowCount(0)
        for b in self.buttons:
            b.hide()
        self.segment.setVisible(False)
        self.bar.layout().itemAt(0).widget().hide()
        for page in [self.page, self.diag]:
            self.w.tabs.setTabVisible(self.w.tabs.indexOf(page), False)
        self.w.drives.setCurrentIndex(1)
        self.drive_label.setText(
            "Нет завершённого опыта руки. Результаты появятся после остановки."
        )
        self.drive_joint.hide()
        self.compare_button.hide()
        for plot in (self.torque, self.command):
            plot.clear()
            plot.hide()

    def show(self, result):
        self.result = result
        w = self.w
        keep_phone = (
            w.tabs.currentWidget() is w.phone
            and w.phone.worker
            and w.phone.worker.isRunning()
        )
        w.top.hide()
        w.tabs.show()
        self.bar.show()
        self.bar.layout().itemAt(0).widget().show()
        self.segment.show()
        w.axis.show()
        r = result.report
        w.summary.setText(heading(r))
        self.buttons[0].setVisible((result.root / "arm_report.html").exists())
        self.buttons[1].show()
        self.buttons[2].setVisible(any(result.root.glob("paired-*.json")))
        for page in [self.page, self.diag]:
            w.tabs.setTabVisible(w.tabs.indexOf(page), True)
        if not keep_phone:
            w.tabs.setCurrentWidget(self.page)
        mode = (
            "Предпросмотр • кинематика, точность приводов не оценивается"
            if result.settings["kin"]
            else "1   Воспроизведение команд   ·   цель и факт на одном кадре"
        )
        self.head.setText(mode)
        tabulate(self.joints, JOINT_HEADERS, joint_rows(r))
        self.tip.setText(tip_text(r))
        self.external.setText(
            "3   " + r["external"] + ".  " + r.get("external_note", "")
        )
        self.external.setVisible(True)
        self.notes.setPlainText(
            "\n\n".join([heading(r), *diagnostic_lines(r), protocol_text(r), LAG])
        )
        events = r["diagnostics"]["events"]
        tabulate(
            self.events,
            ["Кадр", "Время, с", "События"],
            ([e["frame"], f"{e['t']:.3f}", e["text"]] for e in events),
        )
        self.events.horizontalHeader().setSectionResizeMode(2, W.QHeaderView.Stretch)
        self.events.resizeRowsToContents()
        with C.QSignalBlocker(self.cursor):
            self.cursor.setRange(0, len(result.frames["time"]) - 1)
            self.cursor.setValue(0)
        self.angles()
        self.drives()
        w.drives.setCurrentIndex(0)
        rows = list(imu_rows(r))
        tabulate(w.table, IMU_HEADERS, rows)
        w.table.setToolTip(
            "Сравнение с идеальной IMU MuJoCo. Дважды щёлкните строку, чтобы открыть сигнал."
        )
        if not rows:
            w.table.setColumnCount(1)
            w.table.setHorizontalHeaderLabels(
                ["Нет сопоставимых IMU и эталона MuJoCo • см. диагностику"]
            )
        self.channels()
        w.statusBar().showMessage(protocol_text(r))

    def angles(self):
        if self.result is None:
            return
        f = self.result.frames
        t = f["time"]
        i = self.joint.currentIndex()
        self.joints.selectRow(i)
        span = self.result.report["joints"][i]["range_deg"]
        reset_plot(
            self.trajectory, JOINTS[i] + " • размах цели " + num(span) + "°", "°"
        )
        curve(self.trajectory, t, f["actual"][:, i], "Модель", COLORS[2])
        curve(self.trajectory, t, f["target"][:, i], "Цель", COLORS[0], True)
        if self.show_tip.isChecked():
            reset_plot(self.difference, "Конец кисти", "см")
            curve(self.difference, t, f["tip"], "Расстояние", COLORS[1])
        else:
            reset_plot(self.difference, "Ошибка сустава", "°")
            curve(self.difference, t, f["error"][:, i], "Факт − цель", COLORS[1])
        self.difference.disableAutoRange(axis="x")
        self.markers = []
        for g in (self.trajectory, self.difference):
            marker = pg.InfiniteLine(pen=pg.mkPen("#afc9df", style=C.Qt.DotLine))
            g.addItem(marker, ignoreBounds=True)
            self.markers.append(marker)
        self.read_frame(self.cursor.value())

    def read_frame(self, k):
        if self.result is None:
            return
        f = self.result.frames
        i = self.joint.currentIndex()
        at = f["time"][k]
        for marker in self.markers:
            marker.setValue(at)
        self.values.setText(
            f"Кадр {k}   ·   {at:.3f} с    |    Цель {num(f['target'][k, i])}°    Факт {num(f['actual'][k, i])}°    Ошибка {num(f['error'][k, i])}°    |    Конец кисти {num(f['tip'][k])} см"
        )

    def pick(self, g, event):
        if self.result is None or event.button() != C.Qt.LeftButton:
            return
        x = g.getViewBox().mapSceneToView(event.scenePos()).x()
        self.cursor.setValue(int(np.argmin(abs(self.result.frames["time"] - x))))

    def pick_imu(self, row, col):
        if self.result is not None and self.w.table.columnCount() == len(IMU_HEADERS):
            self.segment.setCurrentText(self.w.table.item(row, 0).text())
            self.w.axis.setCurrentIndex(AXES.index(self.w.table.item(row, 1).text()))
            self.w.tabs.setCurrentWidget(self.w.wave)

    def focus_event(self, row, col):
        event = self.result.report["diagnostics"]["events"][row]
        for j, name in enumerate(JOINTS):
            if name in event["text"]:
                self.joint.setCurrentIndex(j)
                break
        self.show_tip.setChecked(False)
        self.cursor.setValue(event["frame"])
        self.w.tabs.setCurrentWidget(self.page)
        self.trajectory.setXRange(event["t"] - 0.45, event["t"] + 0.55, padding=0)
        self.w.statusBar().showMessage(f"{event['t']:.3f} с • " + event["text"])

    def compare(self):
        from .replay_study import compare_recording

        root = self.result.root

        def step(i, k):
            self.w.study_progress.emit(
                f"Сравнение приводов • {i + 1}/4 • {MODES[k]} • «Стоп» для отмены"
            )

        self.w.submit(
            lambda: compare_recording(
                root, self.w.worker.isInterruptionRequested, step
            ),
            self.compared,
        )

    def compared(self, result):
        self.dialog = Comparison(
            self.w, self.graph, result, self.drive_joint.currentIndex()
        )
        self.dialog.open()
        self.w.statusBar().showMessage("Сравнение сохранено • " + str(result[0]))

    def drives(self):
        if self.result is None:
            return
        f = self.result.frames
        i = self.drive_joint.currentIndex()
        self.drive_label.setText(
            heading(self.result.report) + " • Команды и моменты в моменты кадров"
        )
        self.drive_joint.show()
        self.compare_button.show()
        self.command.show()
        self.torque.show()
        reset_plot(self.command, JOINTS[i], "°")
        t = f["time"]
        for k, name, color in (
            ("actual", "Факт", COLORS[2]),
            ("target", "Цель", COLORS[0]),
            ("drive", "Уставка", COLORS[1]),
        ):
            y = f[k][:, i]
            curve(
                self.command,
                t,
                np.degrees(y) if k == "drive" else y,
                name,
                color,
                k != "actual",
            )
        torque = f["torque"][:, i]
        reset_plot(
            self.torque,
            "Момент привода" if np.isfinite(torque).any() else "Момент не записан",
            "Н·м",
        )
        curve(self.torque, t, torque, "Привод", COLORS[0])
        self.torque.disableAutoRange(axis="x")

    def channels(self):
        if self.result is None:
            return
        w = self.w
        r = self.result.report
        idx = self.segment.currentIndex()
        part = PARTS[idx]
        i = w.axis.currentIndex()
        a = AXES[i]
        unit = "м/с²" if i < 3 else "рад/с"
        d = self.result.signals.get(part)
        name = SEGMENTS[idx] + " · " + a
        reason = (
            "Кинематика без IMU" if self.result.settings["kin"] else "Нет записи IMU"
        )
        for plot in (w.wave, w.err, w.spec, w.elec, w.volt, w.quant):
            reset_plot(plot, reason)
        if d is None:
            self.sensor_text.setText("2   " + reason + " • подробности в диагностике")
            return
        t = d["time"]
        fs = r["fs"]
        m = r["imu"][part]
        reset_plot(w.wave, name + f" · {fs} Гц", unit)
        reset_plot(
            w.err,
            "Измерение − MuJoCo" if "reference" in d else "Нет синхронного идеала",
            unit,
        )
        fft = m["regular"] and len(t) >= 4
        reset_plot(
            w.spec,
            "Амплитуда • окно Ханна, без среднего"
            if fft
            else "Спектр недоступен • мало отсчётов или разрыв",
            unit,
            "Частота, Гц",
        )
        if "ideal" in d:
            curve(
                w.wave, d["ideal_time"], d["ideal"][:, i], "MuJoCo · 1 кГц", COLORS[3]
            )
        summary = []
        for j, (k, title) in enumerate(
            [*STAGES.items(), ("reference", "MuJoCo на сетке IMU")]
        ):
            if k not in d:
                continue
            if k != "reference":
                curve(w.wave, t, d[k][:, i], title, COLORS[j])
                if "reference" in d:
                    curve(w.err, t, d[k][:, i] - d["reference"][:, i], title, COLORS[j])
                    metric = m["metrics"][k][a]
                    value = (
                        verdict(metric)
                        if metric["accuracy"] is None
                        else num(metric["accuracy"]) + " %"
                    )
                    summary.append(title + " " + value)
            if fft:
                freq, amp = spectrum(d[k][:, i], fs)
                curve(w.spec, freq, amp, title, COLORS[j])
        text = "   →   ".join(summary) if summary else "нет синхронного идеала"
        self.sensor_text.setText(
            "2   IMU относительно MuJoCo  ·  " + name + "  ·  " + text
        )
        profile = self.result.settings["config"]["profile"]
        if "code" in d:
            reset_plot(
                w.elec,
                name
                + " · "
                + ("внешний АЦП" if profile["analog"] else "встроенный АЦП"),
                "Код",
            )
            curve(w.elec, t, d["code"][:, i], "Код", COLORS[2])
        else:
            reset_plot(
                w.elec,
                "Идеальный профиль без АЦП" if profile["ideal"] else "Коды не записаны",
            )
        msg = (
            "Напряжение не записано"
            if profile["analog"]
            else "Внешний аналоговый тракт отсутствует"
        )
        if "voltage" in d:
            reset_plot(w.volt, name + " · после RC", "В")
            curve(w.volt, d["voltage_time"], d["voltage"][:, i], "Вход АЦП", COLORS[0])
        else:
            reset_plot(w.volt, msg)
        if "quant_V" in d:
            reset_plot(w.quant, name + " · ошибка квантования", "В")
            curve(w.quant, t, d["quant_V"][:, i], "Восстановленное − вход", COLORS[1])
        else:
            reset_plot(w.quant, msg)


class Comparison(W.QDialog):
    def __init__(self, parent, graph, result, index):
        super().__init__(parent)
        self.setWindowTitle("MotionLab • четыре привода на одинаковых командах")
        self.resize(1060, 730)
        dest, self.report, self.curves = result
        layout = W.QVBoxLayout(self)
        layout.addWidget(
            label(
                f"Запись {self.report['source']}   ·   {self.report['frames']} кадров   ·   Одинаковые команды и начальные условия. Офлайн использует будущие кадры."
            )
        )
        bar = W.QHBoxLayout()
        layout.addLayout(bar)
        self.joint = W.QComboBox()
        self.joint.addItems(
            [j + "  /  IMU " + s.lower() for j, s in zip(JOINTS, SEGMENTS, strict=True)]
        )
        self.joint.setCurrentIndex(index)
        bar.addWidget(self.joint)
        self.counts = label()
        bar.addWidget(self.counts, 1)
        self.table = W.QTableWidget()
        self.table.setMaximumHeight(175)
        layout.addWidget(self.table)
        legend = W.QHBoxLayout()
        layout.addLayout(legend)
        for key, color in zip(
            self.report["results"],
            ("#ffae67", "#ba97ff", "#4ddbbc", "#70b6ff"),
            strict=True,
        ):
            tag = label("━ " + MODES[key])
            tag.setStyleSheet("color:" + color)
            legend.addWidget(tag)
        legend.addWidget(label("┄ Цель"))
        self.plot = graph("")
        self.err = graph("")
        for w in (self.plot, self.err):
            w.plotItem.legend.hide()
        self.err.setXLink(self.plot)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.err, 1)
        layout.addWidget(
            label(
                "Пик |f| — норма удельной силы идеальной IMU. Момент и насыщение измерены на шаге 1 мс за весь опыт. Кисть — RMSE конца модели только по полным целям. Сравнение с командами не подтверждает точность камеры."
            )
        )
        row = W.QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(
            button(
                "Открыть таблицы CSV",
                lambda: G.QDesktopServices.openUrl(
                    C.QUrl.fromLocalFile(str(dest.resolve()))
                ),
            )
        )
        row.addStretch()
        row.addWidget(button("Закрыть", self.accept))
        self.joint.currentIndexChanged.connect(self.draw)
        self.draw()

    def draw(self):
        i = self.joint.currentIndex()
        t = self.curves["time_s"]
        target = self.curves["target"][:, i]
        reset_plot(self.plot, "Цель и модель", "°")
        reset_plot(self.err, "Факт − цель", "°")
        rows = []
        for (k, g), color in zip(
            self.report["results"].items(),
            ("#ffae67", "#ba97ff", "#4ddbbc", "#70b6ff"),
            strict=True,
        ):
            r = g["joints"][i]
            m = r["metrics"]
            name = MODES[k]
            rows.append(
                [
                    name,
                    *[
                        num(m.get(key))
                        for key in ("rmse", "mae", "maximum", "accuracy")
                    ],
                    num(r["lag_ms"]),
                    num(r["peak_force"]),
                    num(r["torque_nm"]),
                    str(r["saturated_ms"]),
                    num(g["tip_rmse_cm"]),
                    verdict(m),
                ]
            )
            q = self.curves[k][:, i]
            curve(self.plot, t, q, name, color)
            curve(self.err, t, q - target, name, color)
        curve(self.plot, t, target, "Цель", COLORS[3], True)
        self.counts.setText(
            f"Целей {np.isfinite(target).sum()} из {len(t)}   ·   Масштаб {num(self.report['protocol']['angle_deg'])}°   ·   Внешняя валидация не выполнена"
        )
        self.err.disableAutoRange(axis="x")
        tabulate(
            self.table,
            [
                "Режим",
                "RMSE, °",
                "MAE, °",
                "Макс., °",
                "Совп., %",
                "Лаг, мс",
                "|f|, м/с²",
                "Пик, Н·м",
                "Нас., мс",
                "Кисть, см",
                "Критерий",
            ],
            rows,
        )
