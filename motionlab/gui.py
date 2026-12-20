import json
import sys
import traceback
from collections import deque
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import cv2 as cv
import mujoco as mj
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from . import calibration as cal
from . import camera, dsp, vision
from . import experiments as ex
from .android import DIRECT
from .arm_report import prepare
from .electronics import Profile, dac
from .helptext import HANDBOOK, hints
from .paired_view import launch_dialog, open_result
from .phone_panel import PhonePanel
from .physics import Mount, bench
from .results_view import ArmWorkspace, reset_plot
from .retarget import joint_targets
from .session import folder, motion


class Worker(C.QThread):
    result = C.Signal(object)
    error = C.Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.result.emit(self.fn())
        except Exception as e:
            traceback.print_exc()
            self.error.emit(str(e))


def combo(items):
    w = W.QComboBox()
    w.addItems(items)
    return w


def number(lo, hi, value, step=1):
    w = W.QDoubleSpinBox()
    w.setDecimals(4 if step < 1 else 0)
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setValue(value)
    return w


def button(text, fn):
    w = W.QPushButton(text)
    w.clicked.connect(lambda: fn())
    return w


def panel(box=W.QVBoxLayout):
    w = W.QWidget()
    return w, box(w)


def picture(label, im, bgr=False):
    if im is None:
        return
    img = np.ascontiguousarray(im[:, :, ::-1] if bgr else im)
    q = G.QImage(
        img.data, img.shape[1], img.shape[0], img.strides[0], G.QImage.Format_RGB888
    )
    label.setPixmap(
        G.QPixmap.fromImage(q).scaled(
            label.size(), C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation
        )
    )


def view():
    w = W.QLabel()
    w.setMinimumSize(200, 145)
    w.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
    w.setAlignment(C.Qt.AlignCenter)
    return w


def graph(title):
    pg.setConfigOption("foreground", "#c3d6e5")
    w = pg.PlotWidget(background="#101d2c", title=title)
    w.showGrid(x=True, y=True, alpha=0.16)
    w.addLegend(offset=(8, 8))
    return w


class Window(W.QMainWindow):
    pose_displayed = C.Signal(object)
    study_progress = C.Signal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MotionLab  •  Виртуальная измерительная система")
        self.resize(1390, 910)
        self.setStyleSheet("""QWidget{background:#102032;color:#deeaf6;font-size:13px}
        QPushButton,QComboBox,QLineEdit,QDoubleSpinBox,QTabBar::tab{background:#203951;padding:6px;border:1px solid #36516a;border-radius:4px}
        QPushButton:hover,QTabBar::tab:selected{background:#126b70} QPushButton:disabled{color:#698398}
        QHeaderView::section{background:#22415a;padding:3px} QGroupBox{border:0}""")
        self.worker = self.data = self.coeff = self.renderer = None
        self.queue = deque(maxlen=2)
        self.motion_sink = self.queue.append
        self.buf = deque(maxlen=3000)
        self.targets = deque(maxlen=150)
        self.paused = self.shot = self.playing = False
        self.last_root = None
        self.prof = Profile()
        root, v = panel()
        self.setCentralWidget(root)
        bar, h = panel(W.QHBoxLayout)
        v.addWidget(bar)
        self.scene = combo(
            ["Пружина", "Покой", "Сила", "Вращение", "Маятник", "Рука", "Камера / файл"]
        )
        self.start = button("▶  Запуск", self.launch)
        self.pause = button("Пауза", self.toggle)
        self.speed = combo(["1", "0.25", "0.5", "2", "4"])
        for w in [
            W.QLabel("<b>MotionLab</b>"),
            self.scene,
            self.start,
            self.pause,
            button("Стоп", self.stop),
            button("Сброс", self.reset),
            W.QLabel("Скорость стенда ×"),
            self.speed,
            button("Открыть опыт", self.open),
            button("Сохранить", self.save),
        ]:
            h.addWidget(w)
        main = W.QSplitter()
        v.addWidget(main, 1)
        left = self.controls = W.QTabWidget()
        main.addWidget(left)

        def page(title):
            w, f = panel(W.QFormLayout)
            scroll = W.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(w)
            left.addTab(scroll, title)
            return f

        f = page("Стенд")
        self.demo_button = button("Пример защиты", self.example)
        f.addRow(self.demo_button, button("Справка · F1", self.handbook))
        self.study_progress.connect(self.statusBar().showMessage)
        self.help_key = G.QShortcut(G.QKeySequence("F1"), self)
        self.help_key.activated.connect(self.handbook)

        def field(form, label, w):
            form.addRow(label, w)
            return w

        self.freq = field(f, "Частота, Гц", number(0.1, 20, 1, 0.1))
        self.amp = field(f, "Амплитуда, м / рад", number(0.001, 2, 0.08, 0.01))
        self.rate = field(f, "Стол, рад/с", number(-30, 30, 2, 0.1))
        self.force = field(f, "Сила, Н", number(-100, 100, 2, 0.1))
        self.duration = field(f, "Время, с", number(1, 120, 5))
        self.seed = field(f, "Seed", number(0, 999999, 42))
        self.xyz = field(f, "IMU, м или авто", W.QLineEdit("авто"))
        self.rotation = field(f, "IMU XYZ, °", W.QLineEdit("0 0 0"))
        self.spin_axis = field(f, "Ось стола", combo(["Z", "X", "Y"]))
        self.exercise = field(
            f,
            "Рука",
            combo(["Подъём", "Сгибание", "Кисть", "Круг", "Быстрое разгибание"]),
        )
        self.lens = field(f, "Сегменты, м", W.QLineEdit(".31 .26 .12"))
        self.segment = field(f, "IMU руки", combo(["Плечо", "Предплечье", "Кисть"]))
        self.segment.setCurrentIndex(2)
        self.mount_editor = button("Площадки IMU на руке", self.mount_dialog)
        self.arm_mounts = None
        f.addRow(self.mount_editor)
        self.kin = field(f, "Только кинематика", W.QCheckBox())
        self.control = field(
            f,
            "Приводы руки",
            combo(
                [
                    "Позиционные",
                    "Момент · прогноз",
                    "Момент · офлайн JSONL",
                    "Момент · плавный",
                ]
            ),
        )
        self.control.setToolTip(
            "Плавный ограничивает изменение задания ускорения. Для медленных движений. Прогноз работает по прошлым кадрам. Офлайн использует и будущие кадры."
        )
        self.kin.toggled.connect(self.control.setDisabled)
        self.tree = W.QTreeWidget()
        self.tree.setHeaderLabel("Объекты и площадки")
        f.addRow(self.tree)
        self.scene.currentIndexChanged.connect(self.objects)
        self.scene.currentIndexChanged.connect(
            lambda: (
                self.model.setText(
                    "<h2>"
                    + self.scene.currentText()
                    + "</h2>Нажмите «Запуск» для нового опыта"
                )
                if not self.playing and self.start.isEnabled()
                else None
            )
        )
        self.objects()
        f = page("IMU")
        self.profile = field(
            f, "Измерение", combo(["Цифровое", "Аналоговое", "Идеальное", "LSM6DSOX"])
        )
        self.fs = field(
            f, "Частота, Гц", combo(["200", "208", "50", "100", "250", "500", "1000"])
        )
        self.bits = field(f, "Разрядность", number(4, 24, 16))
        self.profile.currentIndexChanged.connect(self.preset)
        f.addRow(W.QLabel("Погрешности и электроника • JSON"))
        self.edit = W.QPlainTextEdit(
            json.dumps(
                {
                    k: v
                    for k, v in asdict(self.prof).items()
                    if k not in ["bits", "fs", "analog", "ideal", "lsm6dsox"]
                },
                indent=1,
            )
        )
        f.addRow(self.edit)
        self.kind = field(
            f, "ФНЧ", combo(["Баттерворт", "Чебышёв I", "FIR", "Среднее"])
        )
        self.cut = field(f, "Срез, Гц", number(0.1, 499, 25, 0.5))
        self.order = field(f, "Порядок IIR", number(1, 10, 2))
        self.window = field(f, "Окно", number(2, 501, 9))
        f.addRow(button("Калибровать • 6 позиций", self.calibrate))
        self.step_button = button("Пошагово • начать с +X", self.next_pose)
        f.addRow(self.step_button)
        self.sequence = None
        f.addRow(
            button("Загрузить поправки", self.load_cal),
            button("Сбросить", self.clear_cal),
        )
        self.cal_status = W.QLabel("Автокалибровка при запуске")
        self.cal_status.setWordWrap(True)
        for signal in [
            self.profile.currentIndexChanged,
            self.bits.valueChanged,
            self.fs.currentIndexChanged,
            self.edit.textChanged,
        ]:
            signal.connect(self.invalidate)
        f.addRow(self.cal_status)
        f = page("Камера")
        f.addRow(button("Phyphox • IMU по Wi-Fi", self.open_phone))
        self.source = field(f, "Устройство", combo([]))
        self.source.setEditable(True)
        f.addRow(button("Обновить", self.refresh), button("Видео / JSONL", self.video))
        self.size = field(f, "Размер", combo(["1280x720", "1920x1080", "640x480"]))
        self.fps = field(f, "Кадр/с", combo(["30", "60"]))
        self.preview = field(f, "Предпросмотр без позы", W.QCheckBox())
        self.rotate = field(f, "Повернуть на 180°", W.QCheckBox())
        self.record = field(f, "Запись AVI", W.QCheckBox())
        self.side = field(f, "Рука", combo(["Правая", "Левая"]))
        self.planar_check = field(f, "Проверять длины в плоскости", W.QCheckBox())
        self.planar_check.setToolTip(
            "Экспериментально. Для неподвижной камеры и движения параллельно кадру. Скачок длины прерывает команды связанных суставов."
        )
        self.cal_path = field(f, "Оптика JSON", W.QLineEdit())
        f.addRow(button("Снять доску", self.take), button("Рассчитать K", self.optics))
        f.addRow(
            button(
                "Загрузить оптику",
                lambda: self.cal_path.setText(self.file("JSON (*.json)")),
            )
        )
        self.devices = W.QPlainTextEdit()
        self.devices.setReadOnly(True)
        f.addRow(self.devices)
        self.source.currentIndexChanged.connect(self.describe)
        self.refresh()
        center, cvbox = panel()
        main.addWidget(center)
        main.setSizes([350, 1030])
        main.setCollapsible(0, False)
        top, h = panel(W.QHBoxLayout)
        self.top = top
        self.real = view()
        self.real.hide()
        self.model = view()
        self.model.setText(
            "<h2>Пружинный стенд</h2>1 кг  ·  1 Гц  ·  80 мм<br><br>Запустите опыт или выберите другую сцену"
        )
        h.addWidget(self.real, 1)
        h.addWidget(self.model, 1)
        self.angle = graph("Суставы • рад")
        h.addWidget(self.angle, 1)
        self.angle.hide()
        cvbox.addWidget(top, 4)
        self.summary = W.QLabel(
            "Выберите сцену и нажмите «Запуск». Внешняя валидация не выполнена."
        )
        self.summary.setWordWrap(True)
        cvbox.addWidget(self.summary)
        self.axis = combo(
            [
                "ax · м/с²",
                "ay · м/с²",
                "az · м/с²",
                "ωx · рад/с",
                "ωy · рад/с",
                "ωz · рад/с",
            ]
        )
        self.axis.currentIndexChanged.connect(self.draw)
        # Панель каналов также используется для открытия отчёта.
        self.tabs = W.QTabWidget()
        cvbox.addWidget(self.tabs, 5)
        self.wave = graph("Сигнал • время, с")
        self.spec = graph("Амплитуда • Гц")
        self.err = graph("Ошибка • время, с")
        self.table = W.QTableWidget()
        self.elec = graph("Коды АЦП")
        self.volt = graph("Напряжение, В")
        self.quant = graph("Ошибка квантования, В")
        self.lab = graph("ЦАП • учебный опыт")
        for w, s in [
            (self.wave, "Сигналы"),
            (self.spec, "Спектр"),
            (self.err, "Ошибка"),
            (self.table, "Валидация"),
            (self.elec, "Коды"),
            (self.volt, "Вольты"),
            (self.quant, "ΔV"),
        ]:
            self.tabs.addTab(w, s)
        w, l = panel()
        self.tone = number(1, 450, 70)
        b, h = panel(W.QHBoxLayout)
        h.addWidget(W.QLabel("Гармоника, Гц"))
        h.addWidget(self.tone)
        h.addWidget(button("АЦП → ЦАП с текущими fs и битами", self.lesson))
        l.addWidget(b)
        l.addWidget(self.lab)
        self.tabs.addTab(w, "ЦАП")
        self.add_broad()
        self.add_drives()
        self.phone = PhonePanel()
        self.phone.paired.clicked.connect(lambda: launch_dialog(self))
        self.tabs.addTab(self.phone, "Phyphox")
        self.analysis = ArmWorkspace(self, graph)
        cvbox.insertWidget(2, self.analysis.bar)
        self.tabs.setCurrentWidget(self.wave)
        self.install_hints()
        self.lesson()
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        self.statusBar().showMessage("Готово")

    def add_broad(self):
        w, l = panel()
        lab = W.QLabel(
            "BROAD  •  Угол между оценённой вертикалью и оптическим эталоном OptiTrack. Единицы — градусы. Курс и точность видеозахвата здесь не проверяются."
        )
        lab.setWordWrap(True)
        l.addWidget(lab)
        tab = W.QTableWidget()
        tab.setColumnCount(6)
        tab.setHorizontalHeaderLabels(
            ["Серия", "Отсчёты", "RMSE баз.", "RMSE VQF", "95% VQF", "Макс. VQF"]
        )
        source = Path(__file__).resolve().parents[1] / "benchmarks/results.json"
        data = json.loads(source.read_text())
        tab.setRowCount(len(data))
        for i, (name, row) in enumerate(data.items()):
            v = row["vqf"]
            for j, item in enumerate(
                [
                    name[:-4],
                    str(v["n"]) + " / " + str(v["movement"]),
                    row["complementary"]["rmse_deg"],
                    v["rmse_deg"],
                    v["p95_deg"],
                    v["max_deg"],
                ]
            ):
                tab.setItem(
                    i,
                    j,
                    W.QTableWidgetItem(
                        item if isinstance(item, str) else f"{item:.3f}"
                    ),
                )
        tab.resizeColumnsToContents()
        l.addWidget(tab)
        l.addWidget(
            W.QLabel(
                "Сохранённый расчёт • Laidig et al., Data 2021 • doi.org/10.3390/data6070072 • CC BY 4.0"
            )
        )
        self.tabs.addTab(w, "BROAD")

    def install_hints(self):
        tips = hints()
        for b in self.findChildren(W.QPushButton):
            key = b.text().lstrip("▶ ").strip()
            if key in tips:
                b.setToolTip(tips[key][0])
        for form in self.findChildren(W.QFormLayout):
            for i in range(form.rowCount()):
                left = form.itemAt(i, W.QFormLayout.LabelRole)
                right = form.itemAt(i, W.QFormLayout.FieldRole)
                if not (
                    left
                    and right
                    and isinstance(left.widget(), W.QLabel)
                    and right.widget()
                ):
                    continue
                entries = tips.get(left.widget().text())
                if entries:
                    detail = entries[-1] if right.widget() is self.side else entries[0]
                    right.widget().setToolTip(detail)
                    left.widget().setToolTip(detail)
        for widget, key in (
            (self.scene, "Сцена"),
            (self.speed, "Скорость стенда ×"),
            (self.axis, "Оси IMU"),
            (self.tone, "Гармоника, Гц"),
            (self.tree, "Объекты и площадки"),
            (self.phone.address, "Адрес"),
            (self.analysis.cursor, "Ползунок кадра"),
            (self.analysis.show_tip, "Ошибка конца кисти, см"),
        ):
            if key in tips:
                widget.setToolTip(tips[key][0])
        for tabs in (self.tabs, self.drives):
            for i in range(tabs.count()):
                key = tabs.tabText(i).split(" • ")[0]
                if key in tips:
                    tabs.setTabToolTip(i, tips[key][0])
        self.edit.setToolTip("Справка F1 → Все поля JSON. Дробные числа через точку.")

    def handbook(self):
        path = HANDBOOK
        if not path.is_file() or not G.QDesktopServices.openUrl(
            C.QUrl.fromLocalFile(str(path))
        ):
            self.fail("Откройте HANDBOOK.html в папке проекта")

    def example(self):
        if self.worker and self.worker.isRunning():
            return self.fail("Сначала остановите опыт")
        from .example import generate

        self.reset()
        self.scene.setCurrentIndex(5)
        self.control.setCurrentIndex(3)
        self.kin.setChecked(False)
        self.duration.setValue(6)
        self.exercise.setCurrentIndex(1)
        self.segment.setCurrentIndex(1)
        self.axis.setCurrentIndex(4)
        self.analysis.joint.setCurrentIndex(1)
        self.analysis.drive_joint.setCurrentIndex(1)
        self.analysis.show_tip.setChecked(False)
        self.submit(
            lambda: generate(self.worker.isInterruptionRequested), self.show_arm
        )
        self.statusBar().showMessage(
            "Пример • виртуальное сгибание 6 с, фиксированные настройки, без камеры"
        )

    def add_drives(self):
        from .drive_report import BENCHMARK, MODES, channel_name, score, series_name

        from .drive_study import BENCHMARK as CONTROL2
        from .drive_study import MODES as SECOND_MODES

        groups = [
            json.loads(path.read_text())["results"] for path in (BENCHMARK, CONTROL2)
        ]
        series = combo(["Контроль 1", "Контроль 2 · плавный"])
        self.control_series = series
        mode_names = {**MODES, "smooth": "Плавный"}
        widget, layout = panel()
        selectors, row = panel(W.QHBoxLayout)
        case = combo([])
        mode = combo([])
        self.control_case = case
        self.control_mode = mode
        row.addWidget(series)
        row.addWidget(case)
        row.addWidget(mode)
        row.addStretch()
        layout.addWidget(selectors)
        caption = W.QLabel()
        caption.setWordWrap(True)
        layout.addWidget(caption)
        table = W.QTableWidget()
        table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        table.verticalHeader().hide()
        columns = [
            "Канал",
            "Ед.",
            "Критерий",
            "Итог",
            "Масштаб",
            "Допуск",
            "RMSE",
            "MAE",
            "Макс.",
            "RMSE 0–6 с",
            "Пик 0–6 с",
        ]
        table.setColumnCount(len(columns))
        table.setHorizontalHeaderLabels(columns)
        layout.addWidget(table)
        note = W.QLabel(
            "Сохранённый расчёт • Синтетические точки и идеальные IMU • Оценка 2–6 с • Внешняя валидация не выполнена"
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        def refresh():
            results = groups[series.currentIndex()]
            report = results[case.currentData()][mode.currentData()]
            counts = " / ".join(str(v) for v in report["accepted"])
            peaks = " / ".join(f"{v:.1f}" for v in report["max_torque_Nm"])
            caption.setText(
                f"Плечо, локоть, запястье   •   Принято {counts} из {report['frames']}   •   Пик момента {peaks} Н·м"
            )
            table.setRowCount(len(report["channels"]))
            for i, (key, m) in enumerate(report["channels"].items()):
                absolute = m["accuracy"] is None
                values = [
                    channel_name(key),
                    m["unit"],
                    "Допуск" if absolute else "≥ 90%",
                    score(m, 2) + ("" if absolute else "%"),
                ]
                for field in (
                    "scale",
                    "tolerance",
                    "rmse",
                    "mae",
                    "maximum",
                    "all_rmse",
                    "all_peak_error",
                ):
                    values.append(f"{m[field]:.4g}" if field in m else "—")
                for j, value in enumerate(values):
                    item = W.QTableWidgetItem(value)
                    if j == 3:
                        item.setForeground(
                            G.QColor("#73e2c0" if m["passed"] else "#ffae85")
                        )
                    table.setItem(i, j, item)
            table.resizeColumnsToContents()

        def select_series(index):
            with C.QSignalBlocker(case), C.QSignalBlocker(mode):
                case.clear()
                mode.clear()
                for key in groups[index]:
                    case.addItem(series_name(key), key)
                for key in SECOND_MODES if index else MODES:
                    mode.addItem(mode_names[key], key)
            refresh()

        case.currentIndexChanged.connect(refresh)
        mode.currentIndexChanged.connect(refresh)
        series.currentIndexChanged.connect(select_series)
        select_series(0)
        self.drives = W.QTabWidget()
        self.drives.addTab(widget, "Сохранённые контрольные опыты • синтетика")
        self.tabs.addTab(self.drives, "Приводы")

    def open_phone(self):
        self.tabs.show()
        self.tabs.setCurrentWidget(self.phone)
        self.phone.address.setFocus()

    def objects(self):
        self.tree.clear()
        if self.scene.currentIndex() < 5:
            items = ["Стенд"]
        else:
            items = ["Плечо", "Предплечье", "Кисть"]
        for name in items:
            item = W.QTreeWidgetItem(self.tree, [name])
            W.QTreeWidgetItem(item, ["IMU • акселерометр + гироскоп"])
        self.tree.expandAll()

    def file(self, mask):
        return W.QFileDialog.getOpenFileName(self, "Открыть", "", mask)[0]

    def refresh(self):
        self.source.clear()
        self.sources = camera.devices()
        self.source.addItems([*self.sources, DIRECT])
        self.describe()

    def describe(self):
        path = self.source.currentText()
        if path == DIRECT:
            self.devices.setPlainText(
                "Задняя камера • USB-отладка, scrcpy 5.0.1. Начните с 1280×720 при 30 кадр/с. Для SM-A566E штатные 60 кадр/с не заявлены. Без звука и захвата экрана."
            )
        elif path:
            self.devices.setPlainText(
                self.sources.get(path, "") + "\n" + camera.formats(path)
            )
        else:
            self.devices.setPlainText("Нет выбранного устройства")

    def video(self):
        s = self.file("Видео или траектория (*.avi *.mp4 *.mkv *.mov *.gif *.jsonl)")
        if s:
            self.source.setEditText(s)

    def take(self):
        if not (
            self.worker and self.worker.isRunning() and self.scene.currentIndex() == 6
        ):
            return self.fail("Сначала запустите камеру")
        self.shot = True

    def consume(self):
        b = self.shot
        self.shot = False
        return b

    def optics(self):
        root = W.QFileDialog.getExistingDirectory(self, "Каталог кадров", "runs")
        if not root:
            return
        source = self.source.currentText()
        path = str(Path(root) / "optics.json")

        def done(rms):
            self.cal_path.setText(path)
            self.summary.setText(f"Ошибка репроекции {rms:.3f} пикс.")

        self.submit(
            lambda: vision.calibrate(
                (cv.imread(str(p)) for p in Path(root).glob("*.png")), path, source
            ),
            done,
        )

    def preset(self, index):
        hardware = index == 3
        if hardware:
            self.fs.setCurrentText("208")
            self.bits.setValue(16)
        self.fs.setEnabled(not hardware)
        self.bits.setEnabled(not hardware)

    def config(self):
        p = Profile(
            **json.loads(self.edit.toPlainText()),
            fs=int(self.fs.currentText()),
            bits=int(self.bits.value()),
            analog=self.profile.currentIndex() == 1,
            ideal=self.profile.currentIndex() == 2,
            lsm6dsox=self.profile.currentIndex() == 3,
        )
        pos = (
            None
            if self.xyz.text() == "авто"
            else tuple(map(float, self.xyz.text().split()))
        )
        if pos is not None and len(pos) != 3:
            raise ValueError("Введите три координаты через пробел")
        from scipy.spatial.transform import Rotation

        rot = Rotation.from_euler(
            "xyz", np.array(self.rotation.text().split(), float), degrees=True
        )
        return ex.Config(
            ["spring", "rest", "linear", "spin", "pendulum", "arm", "capture"][
                self.scene.currentIndex()
            ],
            self.freq.value(),
            self.amp.value(),
            self.rate.value(),
            self.force.value(),
            self.duration.value(),
            int(self.seed.value()),
            p,
            self.cut.value(),
            int(self.order.value()),
            ["butter", "cheby", "fir", "mean"][self.kind.currentIndex()],
            int(self.window.value()),
            pos,
            tuple(np.eye(3, dtype=int)[self.spin_axis.currentIndex() - 1].tolist()),
            tuple(np.roll(rot.as_quat(), 1)),
        )

    def invalidate(self):
        self.coeff = None
        self.sequence = None
        self.step_button.setText("Пошагово • начать с +X")
        self.cal_status.setText("Профиль изменён • новая автокалибровка")

    def clear_cal(self):
        self.coeff = [np.vstack([np.eye(3), np.zeros(3)]).tolist()] * 2
        self.cal_status.setText("Поправки отключены")

    def load_cal(self):
        path = self.file("Коэффициенты (*.json)")
        if path:
            try:
                self.coeff = cal.load(path)
                self.cal_status.setText(path)
            except Exception as e:
                self.fail(str(e))

    def next_pose(self):
        if self.worker and self.worker.isRunning():
            return self.fail("Дождитесь окончания операции")
        try:
            c = self.config()
            if not c.speed:
                raise ValueError("Для поворотного стола задайте ненулевую скорость")
            if self.sequence is None or self.sequence[0] != c:
                self.sequence = (
                    c,
                    cal.collect(c.profile, np.random.default_rng(c.seed), c.speed),
                    [],
                )
            _, it, rows = self.sequence
            labels = ["+X", "+Y", "+Z", "−X", "−Y", "−Z"]

            def step():
                row = next(it)
                if len(rows) == 5:
                    coeff = cal.solve(rows + [row])
                    return row, (coeff, cal.verify(c.profile, coeff, c.seed))
                return row, None

            def ready(result):
                row, done = result
                rows.append(row)
                self.summary.setText(
                    f"{labels[len(rows) - 1]} • покой, м/с² {np.round(row[1][:, :3].mean(0), 4)} • стол, рад/с {np.round(row[2][:, 3:].mean(0), 4)}"
                )
                if done:
                    self.finish_cal(done)
                else:
                    self.step_button.setText("Далее • " + labels[len(rows)])

            self.submit(step, ready)
        except Exception as e:
            self.fail(str(e))

    def finish_cal(self, result):
        self.sequence = None
        self.step_button.setText("Пошагово • начать с +X")
        self.coeff, check = result
        root = folder()
        root.mkdir(parents=True)
        cal.save(root / "coefficients.json", self.coeff)
        (root / "check.json").write_text(json.dumps(check, indent=2, allow_nan=False))
        self.cal_status.setText("Поправки и независимая проверка в " + str(root))
        lines = []
        for i, k in enumerate(["acc", "gyro"]):
            lines.append(
                f"{'Акс., м/с²' if i == 0 else 'Гиро, рад/с'} • ноль {np.round(self.coeff[i][3], 5)} • RMSE {np.round(check[k]['before']['rmse'], 4)} → {np.round(check[k]['after']['rmse'], 4)}"
            )
        self.summary.setText("\n".join(lines))
        self.statusBar().showMessage("Калибровка завершена")

    def calibrate(self):
        try:
            c = self.config()
        except Exception as e:
            return self.fail(str(e))

        def task():
            coeff = cal.calibrate(c.profile, np.random.default_rng(c.seed), c.speed)
            return coeff, cal.verify(c.profile, coeff, c.seed)

        self.submit(task, self.finish_cal)

    def submit(self, fn, done):
        if self.worker and self.worker.isRunning():
            return self.fail("Дождитесь остановки текущего опыта")
        self.cancelled = False
        self.start.setEnabled(False)
        self.demo_button.setEnabled(False)
        self.statusBar().showMessage("Выполняется…")
        self.scene.setEnabled(False)
        self.worker = Worker(fn)
        self.callback = done
        self.worker.result.connect(self.dispatch)
        self.worker.error.connect(self.fail)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    @C.Slot(object)
    def dispatch(self, result):
        try:
            if not self.cancelled or self.callback == self.motion_done:
                self.callback(result)
        except Exception as e:
            self.fail(str(e))

    def finished(self):
        self.scene.setEnabled(True)
        self.start.setEnabled(True)
        self.demo_button.setEnabled(True)
        if self.statusBar().currentMessage() == "Выполняется…":
            self.statusBar().showMessage("Готово")

    def fail(self, msg):
        self.statusBar().showMessage("Ошибка • " + msg)

    def stop(self):
        self.cancelled = True
        self.playing = self.paused = False
        self.pause.setText("Пауза")
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            if self.callback == self.motion_done:
                self.statusBar().showMessage("Остановка • подготовка отчёта…")

    def toggle(self):
        if self.scene.currentIndex() == 6 and (
            self.source.currentText() == DIRECT
            or self.source.currentText().startswith("/dev/")
        ):
            return self.fail("Для живой камеры используйте «Стоп»")
        self.paused = not self.paused
        self.pause.setText("Продолжить" if self.paused else "Пауза")
        self.pause.setToolTip(
            "Приостановить или продолжить показ стенда, файла или упражнения."
        )

    def reset(self):
        self.stop()
        self.data = None
        self.last_root = None
        self.analysis.clear()
        self.analysis.bar.show()
        self.model.show()
        self.real.hide()
        self.angle.hide()
        self.tabs.show()
        self.axis.show()
        self.queue.clear()
        self.buf.clear()
        self.targets.clear()
        self.real.clear()
        self.model.clear()
        for g in [
            self.wave,
            self.spec,
            self.err,
            self.elec,
            self.volt,
            self.quant,
            self.angle,
        ]:
            g.clear()
        self.table.clear()
        self.table.setRowCount(0)
        self.table.setColumnCount(0)
        self.summary.clear()
        for g in (self.wave, self.spec, self.err, self.elec, self.volt, self.quant):
            reset_plot(g, "Нет данных • запустите опыт")

    def launch(self):
        self.reset()
        try:
            c = self.config()
            coeff = None if c.profile.ideal else self.coeff
            if self.scene.currentIndex() < 5:
                self.real.hide()
                self.angle.hide()
                self.submit(lambda: ex.run(c, coeff), self.show_data)
                return
            s = self.source.currentText() if c.mode == "capture" else "exercise"
            if not s:
                raise ValueError("Выберите устройство или файл")
            preview = (
                self.preview.isChecked()
                and s != "exercise"
                and not s.endswith(".jsonl")
            )
            control = (
                "position"
                if preview or self.kin.isChecked()
                else ("position", "predict", "offline", "smooth")[
                    self.control.currentIndex()
                ]
            )
            if control == "offline" and not s.endswith(".jsonl"):
                raise ValueError(
                    "Для офлайн-режима выберите frames.jsonl во вкладке камеры"
                )
            self.real.setVisible(s != "exercise" and not s.endswith(".jsonl"))
            self.angle.setVisible(not preview)
            self.model.setVisible(not preview)
            self.tabs.setVisible(not preview)
            self.axis.setVisible(not preview)
            self.analysis.bar.setVisible(not preview)
            if not preview:
                self.drives.setCurrentIndex(0)
                self.analysis.drive_label.setText(
                    "Текущий захват • уставки и моменты появятся после остановки."
                )
                for g in (self.spec, self.err, self.elec, self.volt, self.quant):
                    reset_plot(
                        g,
                        "После остановки"
                        if not self.kin.isChecked()
                        else "Кинематика без IMU",
                    )
                reset_plot(
                    self.wave,
                    "IMU • последние отсчёты"
                    if not self.kin.isChecked()
                    else "Кинематика без IMU",
                )
                self.table.setColumnCount(1)
                self.table.setHorizontalHeaderLabels(
                    ["Расчёт после остановки • для динамической руки"]
                )
                self.table.horizontalHeader().setStretchLastSection(True)
                self.angle.setTitle("Плечо · локоть · кисть   |   пунктир — цель")
                self.angle.setLabel("bottom", "Время, с")
                self.angle.setLabel("left", "рад")
            if self.tabs.currentWidget() is not self.phone:
                self.tabs.setCurrentWidget(self.wave)
            o = dict(
                source=s,
                mounts=self.arm_mounts,
                exercise=["lift", "curl", "wrist", "circle", "reach"][
                    self.exercise.currentIndex()
                ],
                kin=self.kin.isChecked(),
                control=control,
                right=self.side.currentIndex() == 0,
                planar_check=self.planar_check.isChecked()
                and s != "exercise"
                and not s.endswith(".jsonl")
                and not preview,
                config=c,
                coeff=coeff,
                preview=preview,
                camera_cal=self.cal_path.text(),
                record=self.record.isChecked(),
                rotate=self.rotate.isChecked(),
                size=list(map(int, self.size.currentText().split("x"))),
                fps=int(self.fps.currentText()),
                lengths=list(map(float, self.lens.text().split())),
            )
            if (
                self.phone.worker
                and self.phone.worker.isRunning()
                and self.phone.current
                and self.phone.current["measuring"]
            ):
                o["phyphox_run"] = self.phone.current["root"]

            def capture():
                path = motion(
                    o,
                    self.motion_sink,
                    self.worker.isInterruptionRequested,
                    lambda: self.paused,
                    self.consume,
                )
                if preview or not (Path(path) / "frames.jsonl").stat().st_size:
                    return path
                return path, prepare(path)

            self.submit(capture, self.motion_done)
        except Exception as e:
            self.fail(str(e))

    def mount_dialog(self):
        from scipy.spatial.transform import Rotation

        dialog = W.QDialog(self)
        dialog.setWindowTitle("Установка IMU относительно начала сегмента")
        layout = W.QVBoxLayout(dialog)
        tab = W.QTableWidget(3, 6)
        tab.setHorizontalHeaderLabels(
            ["X, м", "Y, м", "Z, м", "Rx, °", "Ry, °", "Rz, °"]
        )
        tab.setVerticalHeaderLabels(["Плечо", "Предплечье", "Кисть"])
        a = self.arm_mounts
        if not a:
            try:
                lengths = list(map(float, self.lens.text().split()))
                if len(lengths) != 3:
                    raise ValueError()
            except ValueError:
                return self.fail("Проверьте длины")
            a = [[[0, 0, -0.8 * l], [1, 0, 0, 0]] for l in lengths]
        for j, (pos, q) in enumerate(a):
            rot = Rotation.from_quat(np.roll(q, -1)).as_euler("xyz", degrees=True)
            for i, v in enumerate([*pos, *rot]):
                w = number(
                    -360 if i >= 3 else -1,
                    360 if i >= 3 else 1,
                    float(v),
                    1 if i >= 3 else 0.01,
                )
                tab.setCellWidget(j, i, w)
        layout.addWidget(tab)
        layout.addWidget(button("Применить для следующего опыта", dialog.accept))
        dialog.resize(780, 240)
        if dialog.exec():
            self.arm_mounts = []
            for j in range(3):
                v = [tab.cellWidget(j, i).value() for i in range(6)]
                q = Rotation.from_euler("xyz", v[3:], degrees=True).as_quat()
                self.arm_mounts.append([v[:3], np.roll(q, 1).tolist()])

    def motion_done(self, outcome):
        path, result = outcome if isinstance(outcome, tuple) else (outcome, None)
        self.last_root = str(path)
        while self.queue:
            self.tick()
        if result is not None:
            self.analysis.show(result)
        else:
            self.statusBar().showMessage("Запись • " + str(path))

    def show_arm(self, result):
        self.reset()
        self.motion_done((result.root, result))

    def save(self):
        if self.analysis.result is not None:
            source = self.analysis.result.root / "arm_report.html"
            dest, _ = W.QFileDialog.getSaveFileName(
                self, "Копия отчёта", str(source.parent.name) + ".html", "HTML (*.html)"
            )
            if dest and Path(dest).resolve() != source.resolve():
                try:
                    Path(dest).write_bytes(source.read_bytes())
                    self.statusBar().showMessage("Сохранено • " + dest)
                except OSError as exc:
                    self.fail(str(exc))
            return
        if self.data is None:
            return self.fail(
                "Результаты руки сохраняются автоматически. Для стенда сначала выполните опыт"
            )
        result = self.data
        path = folder()
        self.submit(
            lambda: ex.export(path, result), lambda _: self.motion_done(str(path))
        )

    def open(self):
        p = W.QFileDialog.getExistingDirectory(
            self, "Папка стенда или совместного опыта", "runs"
        )
        if not p:
            return
        if self.worker and self.worker.isRunning():
            return self.fail("Дождитесь окончания записи")
        if (Path(p) / "frames.jsonl").is_file() and (
            Path(p) / "settings.json"
        ).is_file():
            self.submit(lambda: prepare(p), self.show_arm)
        elif not open_result(self, p):
            self.submit(lambda: ex.reopen(p), self.show_data)

    def show_data(self, result):
        self.reset()
        self.tabs.setCurrentWidget(self.wave)
        self.data = result
        self.model.show()
        self.tabs.show()
        self.axis.show()
        self.angle.hide()
        self.real.hide()
        t, d, r = result
        cfg = r["config"]
        self.draw()
        self.statusBar().showMessage(r["external"])
        try:
            if self.renderer:
                self.renderer.close()
            self.e = bench(
                cfg["mode"],
                mounts=[Mount(pos=r["mount"], quat=cfg.get("quat", (1, 0, 0, 0)))],
                axis=cfg.get("axis", (0, 0, 1)),
                dt=1 / (1040 if cfg["profile"]["fs"] == 208 else 1000),
                **{k: cfg[k] for k in ("freq", "amplitude", "speed", "force")},
            )
            self.renderer = mj.Renderer(self.e.m, height=320, width=640)
            self.cam = mj.MjvCamera()
            mj.mjv_defaultCamera(self.cam)
            self.cam.distance = 1.6 if cfg["mode"] == "pendulum" else 0.68
            self.cam.elevation = -22
            self.cam.azimuth = 100
            self.playing = True
            self.last = monotonic()
            self.paused = False
        except Exception as e:
            self.playing = False
            self.fail(str(e))

    def tick(self):
        now = monotonic()
        if self.playing:
            dt = now - self.last
            self.last = now
            if not self.paused:
                self.e.step(
                    max(
                        1,
                        round(
                            dt / self.e.m.opt.timestep * float(self.speed.currentText())
                        ),
                    )
                )
                cfg = self.data[2]["config"]
                if cfg["mode"] == "linear":
                    self.cam.lookat[0] = self.e.d.qpos[0]
                if cfg["mode"] == "pendulum":
                    self.cam.lookat[2] = -0.24
                self.renderer.update_scene(self.e.d, camera=self.cam)
                picture(self.model, self.renderer.render())
                self.playing = self.e.d.time < cfg["seconds"]
                self.cursor.setValue(self.e.d.time)
        if self.queue:
            im, scene, d, a, s = self.queue.popleft()
            picture(self.model, scene)
            picture(self.real, im, True)
            self.summary.setText(s + f" · до GUI {(now - d['received']) * 1000:.0f} мс")
            if "actual" in d:
                self.pose_displayed.emit(d)
                self.targets.append(
                    [
                        d["sim_s"],
                        *joint_targets(d),
                        *d["actual"],
                    ]
                )
                q = np.array(self.targets)
                self.angle.clear()
                for j, color in enumerate(["#66e2d0", "#ffb768", "#93aaff"]):
                    for k, sty in [(1, C.Qt.DashLine), (4, C.Qt.SolidLine)]:
                        self.angle.plot(
                            q[:, 0],
                            q[:, j + k],
                            connect="finite",
                            pen=pg.mkPen(color, width=2, style=sty),
                            name=("Плечо", "Локоть", "Запястье")[j] if k == 4 else None,
                        )
            if a.size:
                self.buf.extend(a)
                z = np.array(self.buf)
                self.wave.clear()
                self.wave.setLabel(
                    "left", "м/с²" if self.axis.currentIndex() < 3 else "рад/с"
                )
                base = 1 + 18 * self.segment.currentIndex() + self.axis.currentIndex()
                for j, (color, label) in enumerate(
                    [
                        ("#ffab65", "Измерение"),
                        ("#b4a1fe", "Поправка"),
                        ("#36dac4", "ФНЧ"),
                    ]
                ):
                    self.wave.plot(z[:, 0], z[:, base + j * 6], pen=color, name=label)

    def lesson(self):
        fs = int(self.fs.currentText())
        b = int(self.bits.value())
        t, x, c, y = dsp.sampling(self.tone.value(), fs, b)
        hold, f = dac(c, b, 2.0, fs, 0.4 * fs)
        u = np.arange(len(f)) / (20 * fs)
        self.lab.clear()
        for a, v, n, col in [
            (u, np.sin(2 * np.pi * self.tone.value() * u), "Вход", "#999aaa"),
            (u, hold - 1, "Удержание", "#ffa256"),
            (u, f - 1, "RC", "#5adfbd"),
        ]:
            self.lab.plot(a, v, pen=col, name=n)
        self.lab.setXRange(0, 0.15)
        self.lab.setTitle(
            f"Пик после АЦП {dsp.stats(y, fs)['frequency']} Гц • Найквист {fs / 2:g} Гц"
        )

    def draw(self):
        if self.analysis.result is not None:
            return self.analysis.channels()
        if self.data is None:
            return
        t, d, r = self.data
        i = self.axis.currentIndex()
        fs = r["config"]["profile"]["fs"]
        unit = "м/с²" if i < 3 else "рад/с"
        reset_plot(self.wave, "Стенд • " + ex.AXES[i], unit)
        reset_plot(self.err, "Ошибка относительно эталона", unit)
        reset_plot(self.spec, "Амплитуда", unit, "Частота, Гц")
        reset_plot(self.elec, "Коды АЦП" if "code" in d else "Коды недоступны", "Код")
        reset_plot(
            self.volt, "Напряжение" if "voltage" in d else "Нет аналогового входа", "В"
        )
        reset_plot(
            self.quant,
            "Ошибка квантования" if "quant_V" in d else "Нет аналогового входа",
            "В",
        )
        for k, n, col in [
            ("raw", "Измерение", "#ffab65"),
            ("calibrated", "Поправка", "#b4a1fe"),
            ("filtered", "ФНЧ", "#36dac4"),
            ("reference", "Эталон", "#e5ecf1"),
        ]:
            self.wave.plot(t, d[k][:, i], pen=col, name=n)
            if k != "reference":
                self.err.plot(t, (d[k] - d["reference"])[:, i], pen=col, name=n)
            self.spec.plot(*dsp.spectrum(d[k][:, i], fs), pen=col, name=n)
        self.cursor = pg.InfiniteLine(0, pen="#7c9db1")
        self.wave.addItem(self.cursor)
        if "code" in d:
            self.elec.plot(t, d["code"][:, i], pen=None, symbol="o", symbolSize=3)
        if "voltage" in d:
            self.volt.plot(
                np.arange(len(d["voltage"])) / (1040 if fs == 208 else 1000),
                d["voltage"][:, i],
            )
            self.quant.plot(t, d["quant_V"][:, i])
        a = ex.AXES[i]
        m = r["metrics"]["filtered"][a]
        self.summary.setText(
            f"{a}  •  RMSE {m['rmse']:.5g}  •  RMS {r['statistics']['filtered'][a]['rms']:.5g}  •  "
            + (
                "допуск " + str(m["tolerance"])
                if m["accuracy"] is None
                else f"{m['accuracy']:.2f} %"
            )
            + "  •  "
            + ("пройден" if m["passed"] else "не пройден")
        )
        keys = [
            "mae",
            "rmse",
            "maximum",
            "nrmse",
            "accuracy",
            "correlation",
            "lag_s",
            "passed",
        ]
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setColumnCount(9)
        self.table.setHorizontalHeaderLabels(
            ["Канал", "MAE", "RMSE", "Макс.", "NRMSE", "%", "r", "Лаг, с", "Итог"]
        )
        self.table.setRowCount(24)
        for j, (k, v) in enumerate(r["metrics"].items()):
            for l, (a, m) in enumerate(v.items()):
                for h, x in enumerate(
                    [["Физика", "Исходный", "Поправка", "ФНЧ"][j] + " " + a]
                    + [m.get(key) for key in keys]
                ):
                    label = (
                        "—"
                        if x is None
                        else ("да" if x else "нет")
                        if isinstance(x, bool)
                        else f"{x:.5g}"
                        if isinstance(x, float)
                        else str(x)
                    )
                    self.table.setItem(j * 6 + l, h, W.QTableWidgetItem(label))
        self.table.resizeColumnsToContents()

    def closeEvent(self, event):
        self.stop()
        if self.phone.shutdown() or (self.worker and self.worker.isRunning()):
            event.ignore()
            C.QTimer.singleShot(200, self.close)
            return
        if self.renderer:
            self.renderer.close()
        event.accept()


def main():
    app = W.QApplication(sys.argv)
    w = Window()
    w.show()
    return app.exec()
