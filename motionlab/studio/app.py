"""Оболочка пользователя. При запуске не открывает камеру и не загружает MuJoCo."""

import os
import platform
import shutil
import sys
from collections import deque

from ..sport import ROOT, VERSION
from ..sport.catalog import CATALOG, builtin, choices
from ..sport.people import FIELDS, Athlete
from ..sport.store import Store
from .player import Player, Screen, Track, render, skeleton
from .widgets import Switch, ART, CSS, C, G, Job, W, box, button, combo, label, row, svg


class Profile(W.QDialog):
    def __init__(self, parent, entry):
        super().__init__(parent)
        self.setWindowTitle("Профиль спортсмена")
        self.resize(C.QSize(665, 670).boundedTo(parent.screen().availableSize()))
        outer = W.QVBoxLayout(self)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        panel, l = box("", False, 10, 9)
        scroll.setWidget(panel)
        outer.addWidget(scroll)
        l.addWidget(label("Профиль спортсмена", "title"))
        self.name = W.QLineEdit(entry.get("name", ""))
        self.name.setPlaceholderText("Имя или псевдоним")
        l.addWidget(self.name)
        self.options = {}
        for field, title, options in (
            ("stance", "Стойка", ["Левая впереди", "Правая впереди"]),
            ("hand", "Ведущая рука", ["Не указана", "Правая", "Левая"]),
            (
                "level",
                "Подготовка",
                ["Не указан", "Начальный", "Средний", "Продвинутый"],
            ),
        ):
            self.options[field] = w = combo(options)
            w.setCurrentText(entry.get(field, options[0]))
            l.addWidget(row(title, None, w))
        l.addWidget(
            label(
                "Размеры необязательны. Длины в сантиметрах, масса в кг.", "muted", True
            )
        )
        self.values = {}
        grid = W.QGridLayout()
        for i, (k, title) in enumerate(FIELDS.items()):
            v = W.QDoubleSpinBox()
            v.setRange(0, 400)
            v.setDecimals(1)
            v.setSpecialValueText("Нет данных")
            v.setValue(entry.get(k, 0))
            grid.addWidget(label(title), i // 2, i % 2 * 2)
            grid.addWidget(v, i // 2, i % 2 * 2 + 1)
            self.values[k] = v
        l.addLayout(grid)
        l.addWidget(
            label(
                "Для бокса и калистеники укажите плечо и предплечье. Для прыжков — длину ноги и ширину плеч. Остальные сведения служат для журнала. Как измерять — в разделе «Инструкция».",
                "muted",
                True,
            )
        )
        outer.addWidget(
            row(
                None,
                button("Отмена", self.reject),
                button("Сохранить профиль", self.save, "primary"),
            )
        )

    def save(self):
        try:
            a = Athlete(
                name=self.name.text().strip(),
                **{k: v.value() for k, v in self.values.items()},
                **{k: w.currentText() for k, w in self.options.items()},
            )
            self.entry = a.data()
            self.accept()
        except ValueError as exc:
            W.QMessageBox.warning(self, "Профиль", str(exc))


class Studio(W.QMainWindow):
    def __init__(self, db=None):
        super().__init__()
        self.db = db or Store()
        self.setWindowTitle("MotionLab   •   Тренировки")
        self.setWindowIcon(G.QIcon(str(ART / "mark.svg")))
        self.resize(C.QSize(1270, 860).boundedTo(self.screen().availableSize()))
        self.setMinimumSize(760, 550)
        if "Manrope" not in G.QFontDatabase.families():
            for font in ART.glob("Manrope-*.ttf"):
                G.QFontDatabase.addApplicationFont(str(font))
        self.setStyleSheet(CSS)
        self.worker = self.live = None
        self.closing = False
        self.pending = deque(maxlen=1)
        self.prefs = next(iter(self.db.items("settings")), dict(overlay=True))
        shell, layout = box("shell", True, 0, 0)
        self.setCentralWidget(shell)
        rail, side = box("rail", False, 16, 6)
        self.rail = rail
        self.side = side
        rail.setFixedWidth(223)
        side.addSpacing(9)
        self.brand = label("MotionLab", "brand")
        side.addWidget(row(svg("mark", (36, 36)), self.brand))
        side.addSpacing(18)
        self.nav = {}
        for i, (title, handler) in enumerate(
            [
                ("Главная", self.home),
                ("Анализ видео", lambda: self.begin("video")),
                ("Live-тренировка", lambda: self.begin("live")),
                ("Эталоны", self.library),
                ("Спортсмены", self.profiles),
                ("История", self.history),
                ("Инструкция", self.guide),
                ("Настройки", self.settings),
            ]
        ):
            if i == 6:
                side.addStretch()
            b = button(title, handler, "nav")
            b.setCheckable(True)
            b.setIcon(self.icon(i))
            b.setIconSize(C.QSize(23, 21))
            side.addWidget(b)
            self.nav[title] = b
        side.addSpacing(10)
        self.local = label("  ●   Локальный режим", "lime")
        side.addWidget(self.local)
        layout.addWidget(rail)
        self.scroller = W.QScrollArea()
        self.scroller.setWidgetResizable(True)
        self.scroller.setHorizontalScrollBarPolicy(C.Qt.ScrollBarAsNeeded)
        layout.addWidget(self.scroller, 1)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(33)
        self.fullscreen = G.QShortcut(G.QKeySequence("F11"), self)
        self.fullscreen.activated.connect(
            lambda: self.showNormal() if self.isFullScreen() else self.showFullScreen()
        )
        self.home()

    def icon(self, n):
        from PySide6.QtSvg import QSvgRenderer

        paths = [
            "M3 11L12 3L21 11V21H15V14H9V21H3Z",
            "M3 4H21V20H3ZM10 8L16 12L10 16Z",
            "M2 6H15V18H2ZM15 10L22 6V18L15 14",
            "M4 3H20V18H6Q2 18 4 21H20M8 3V18",
            "M8 3A4 4 0 1 0 8.1 3M1 21V18Q1 13 8 13Q15 13 15 18V21M16 4Q22 6 16 11M18 14Q23 15 22 21",
            "M3 11A9 9 0 1 1 5 18M3 5V11H9M12 7V12L16 14",
            "M12 6Q9 3 2 4V19Q8 18 12 21Q16 18 22 19V4Q16 3 12 6V21",
            "M3 6H8M13 6H21M3 17H13M18 17H21M10 3V9M16 14V20",
        ]
        svgdata = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 26 24"><path d="{paths[n]}" stroke="#e5e6eb" stroke-width="1.7" fill="none" stroke-linejoin="round" stroke-linecap="round"/></svg>'
        pm = G.QPixmap(46, 42)
        pm.fill(C.Qt.transparent)
        qp = G.QPainter(pm)
        QSvgRenderer(svgdata.encode()).render(qp)
        qp.end()
        return G.QIcon(pm)

    def page(self, tab, title, desc="", action=None):
        for name, b in self.nav.items():
            b.setChecked(name == tab)
        old = self.scroller.takeWidget()
        if old is not None:
            old.hide()
            old.deleteLater()
        self.canvas, self.body = box("canvas", False, 28, 15)
        self.scroller.setWidget(self.canvas)
        self.scroller.verticalScrollBar().setValue(0)
        self.body.addWidget(
            row((label(title, "title", True), 1), *([action] if action else []))
        )
        if desc:
            self.body.addWidget(label(desc, "muted", True))
        self.message = label("", "warn", True)
        self.message.hide()
        self.body.addWidget(self.message)
        return self.body

    def warn(self, s):
        self.message.setText(str(s))
        self.message.show()
        self.scroller.ensureWidgetVisible(self.message)

    def home(self):
        from .widgets import sport_cards

        l = self.page(
            "Главная", "Новая тренировка", action=button("Как снимать", self.guide)
        )
        selected = self.prefs.get("exercise", "jab")
        if selected not in CATALOG:
            selected = "jab"
        exercise = combo()
        exercise.setAccessibleName("Упражнение")
        self.pick_exercise = exercise

        def sport_changed(sport):
            with C.QSignalBlocker(exercise):
                exercise.clear()
                for key, cfg in CATALOG.items():
                    if cfg.sport == sport:
                        exercise.addItem(cfg.name, key)
                exercise.setCurrentIndex(max(0, exercise.findData(selected)))
            update()

        def update():
            key = exercise.currentData()
            if key:
                count.setVisible(len(CATALOG[key].counts) > 1)
                self.prefs["exercise"] = key

        def start(kind):
            from .wizard import Wizard

            self.flow = Wizard(self, kind)
            self.flow.configure(
                exercise.currentData(), count.currentData() if count.isVisible() else 1
            )

        l.addWidget(label("ВИД СПОРТА", "tag"))
        l.addWidget(
            sport_cards(
                dict.fromkeys(x.sport for x in CATALOG.values()),
                CATALOG[selected].sport,
                sport_changed,
            )
        )
        from .widgets import SportCard

        for card in self.canvas.findChildren(SportCard):
            card.setFixedHeight(max(170, min(345, int(self.height() * 0.31))))
        c, d = box()
        d.addWidget(label("УПРАЖНЕНИЕ", "tag"))
        count = combo([("1 человек", 1), ("2 человека", 2)])
        count.setAccessibleName("Количество участников")
        count.setMaximumWidth(195)
        d.addWidget(row((exercise, 1), count))
        exercise.currentIndexChanged.connect(update)
        sport_changed(CATALOG[selected].sport)
        video = button("Анализ видео", lambda: start("video"), "primary")
        live = button("Live-тренировка", lambda: start("live"))
        for j, b in enumerate((video, live)):
            b.setIcon(self.icon(j + 1))
            b.setIconSize(C.QSize(24, 22))
            b.setMinimumHeight(50)
        d.addWidget(row((video, 1), (live, 1)))
        l.addWidget(c)
        if self.db.items("history"):
            l.addWidget(
                row(
                    label("Последняя тренировка", "h2"),
                    None,
                    button("Вся история", self.history),
                )
            )
            self.sessions(l, 1)
        if (ROOT / "sample.webm").is_file():
            c, d = box("soft", True, 18)
            d.addWidget(
                label("Без камеры   /   Прыжки «звезда» · 6 секунд", "muted", True), 1
            )
            d.addWidget(button("Разобрать пример", self.sample))
            l.addWidget(c)
        l.addStretch()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, "nav"):
            return
        small = self.width() < 1070 or self.height() < 610
        if self.rail.width() != (72 if small else 224):
            self.rail.setFixedWidth(72 if small else 224)
            self.brand.setVisible(not small)
            self.local.setVisible(not small)
            for title, b in self.nav.items():
                b.setText("" if small else "  " + title)
                b.setAccessibleName(title)
                b.setToolTip(title)
                b.setProperty("compact", small)
                b.style().unpolish(b)
                b.style().polish(b)
        if hasattr(self, "canvas"):
            from .widgets import SportCard

            for card in self.canvas.findChildren(SportCard):
                card.setFixedHeight(max(170, min(345, int(self.height() * 0.31))))

    def begin(self, kind, ex=None):
        from .wizard import Wizard

        self.flow = Wizard(self, kind)
        ex = ex or self.prefs.get("exercise")
        if ex in CATALOG:
            self.flow.ex = ex
        self.flow.select()

    def sample(self):
        from .wizard import Wizard

        self.flow = Wizard(self, "video")
        self.flow.sample()

    def submit(self, name, fn, ok, back):
        if self.worker:
            return
        l = self.page("", name, "Обработка выполняется на этом компьютере.")
        self.image = Screen("Подготовка…")
        self.image.setMinimumHeight(285)
        l.addWidget(self.image, 1)
        self.progress = W.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        l.addWidget(self.progress)
        self.info = label("", "muted", True)
        l.addWidget(self.info)
        l.addWidget(
            row(
                None,
                button(
                    "Отменить",
                    lambda: self.worker and self.worker.requestInterruption(),
                ),
            )
        )
        self.pending.clear()
        self.work(fn, ok, back)

    def work(self, fn, ok, back):
        self.worker = Job(fn)
        self.ready = self.error = None
        self.ok, self.back = ok, back
        self.worker.success.connect(self.received)
        self.worker.fail.connect(self.failed)
        self.worker.finished.connect(self.finished)
        for b in self.nav.values():
            b.setEnabled(False)
        self.worker.start()

    def received(self, data):
        self.ready = data

    def failed(self, msg):
        self.error = msg

    def finished(self):
        self.worker.wait()
        self.worker.deleteLater()
        self.worker = None
        for b in self.nav.values():
            b.setEnabled(True)
        self.live = None
        self.pending.clear()
        if self.closing:
            return self.close()
        if self.error:
            self.back()
            self.warn(self.error)
        else:
            try:
                self.ok(self.ready)
            except Exception as exc:
                self.back()
                self.warn(exc)
        self.ready = None

    def poll(self):
        if self.live is not None:
            self.flow.update_live()
        elif self.pending and self.worker:
            frac, im, pose, issues = self.pending.pop()
            self.progress.setRange(0, 100)
            self.progress.setValue(int(frac * 100))
            self.image.feed(render(im, pose))
            self.info.setText(
                f"{frac * 100:.0f} %   ·   " + (issues[0] if issues else "Поза видна")
            )

    def edit(self, entry=None, then=None):
        old = entry or {}
        d = Profile(self, old)
        if d.exec():
            key = self.db.put("profiles", d.entry, old.get("id"))
            if then:
                then(key)
            else:
                self.profiles()

    def remove(self, group, key, again):
        if (
            W.QMessageBox.question(
                self,
                "Удаление",
                "Удалить запись и её локальные данные? Исходный загруженный файл останется на диске.",
            )
            == W.QMessageBox.Yes
        ):
            try:
                self.db.remove(group, key)
                again()
            except OSError as exc:
                self.warn(exc)

    def profiles(self):
        l = self.page(
            "Спортсмены",
            "Спортсмены",
            "Для каждого участника можно выбрать стойку и указать размеры. Можно тренироваться и без профиля.",
            button("Добавить профиль", self.edit, "primary"),
        )
        profiles = self.db.items("profiles")
        if not profiles:
            l.addWidget(
                label(
                    "Пока нет профилей. Сохраните параметры один раз, чтобы выбирать спортсмена перед тренировкой.",
                    "good",
                    True,
                )
            )
        for e in profiles:
            c, d = box()
            d.addWidget(
                row(
                    (label(e["name"], "h2", True), 1),
                    button("Изменить", lambda old=e: self.edit(old)),
                    button(
                        "Удалить",
                        lambda k=e["id"]: self.remove("profiles", k, self.profiles),
                    ),
                )
            )
            d.addWidget(
                label(
                    e["stance"]
                    + "   ·   "
                    + e["level"]
                    + "   ·   "
                    + "   ".join(f"{v}  {e[k]:g}" for k, v in FIELDS.items() if e[k]),
                    "muted",
                    True,
                )
            )
            l.addWidget(c)
        l.addStretch()

    def library(self):
        l = self.page(
            "Эталоны",
            "Библиотека эталонов",
            "Движения по оптическим записям CMU и видео DVIDS. Для персонального сравнения добавьте видео тренера с того же ракурса.",
            button("Добавить из видео", lambda: self.begin("reference"), "primary"),
        )
        mine = self.db.items("references")
        for r in mine:
            c, d = box("card", True, 14)
            d.addWidget(
                label(
                    r["meta"]["name"]
                    + "   ·   "
                    + CATALOG[r["ex"]].name
                    + "   ·   "
                    + str(r["count"]),
                    "h2",
                    True,
                ),
                1,
            )
            d.addWidget(
                button(
                    "Смотреть", lambda it=r: self.watch(it["ex"], it["count"], None, it)
                )
            )
            d.addWidget(
                button(
                    "Удалить",
                    lambda k=r["id"]: self.remove("references", k, self.library),
                )
            )
            l.addWidget(c)
        for ex, cfg in CATALOG.items():
            c, d = box()
            from .widgets import sport_intro

            intro = sport_intro(cfg)
            intro.setObjectName("")
            intro.layout().setContentsMargins(0, 0, 0, 6)
            d.addWidget(intro)
            for n in cfg.counts:
                for key, name in choices(ex, n):
                    d.addWidget(
                        row(
                            label(
                                name
                                + "   ·   "
                                + ("пара" if n == 2 else "один участник")
                            ),
                            None,
                            button(
                                "Смотреть",
                                lambda e=ex, num=n, k=key: self.watch(e, num, k),
                            ),
                        )
                    )
            l.addWidget(c)
        l.addStretch()

    def watch(self, ex, count, key, item=None):
        from .player import from_saved

        d = W.QDialog(self)
        d.setWindowTitle(CATALOG[ex].name)
        d.resize(800, 545)
        l = W.QVBoxLayout(d)
        if item:
            meta = item["clip"]
            track = from_saved(meta, self.db, item["id"])
            start, stop = meta["start"], meta["stop"]
            source = item["meta"]["source"]
        else:
            track = Track(pose=skeleton(ex, count, key))
            start, stop = 0, track.pose[0][-1]
            source = builtin(ex, count, key)[3]["source"]
        v = Player(track, start, stop)
        l.addWidget(v, 1)
        info = label(source, "muted", True)
        info.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        l.addWidget(info)
        if not item:
            l.addWidget(label(builtin(ex, count, key)[3]["note"], "muted", True))
        d.exec()

    def sessions(self, l, limit=None):
        from .results import Results

        rows = self.db.items("history")[:limit]
        for r in rows:
            c, d = box("card", True, 16)
            d.addWidget(label(CATALOG[r["ex"]].name, "h2", True), 1)
            d.addWidget(
                label(
                    r["date"].replace("T", "  ")[:17]
                    + "    ·    "
                    + ", ".join(x["name"] for x in r["athletes"]),
                    "muted",
                    True,
                ),
                1,
            )
            d.addWidget(
                label(
                    "Повторов   " + " / ".join(str(len(seq)) for seq in r["people"]),
                    "tag",
                )
            )
            d.addWidget(button("Открыть", lambda it=r: Results(self, it)))
            if limit is None:
                d.addWidget(
                    button(
                        "Удалить",
                        lambda k=r["id"]: self.remove("history", k, self.history),
                    )
                )
            l.addWidget(c)
        if not rows:
            c, d = box("soft")
            d.addWidget(
                label(
                    "Здесь появятся повторы, оценки и советы после первого разбора.",
                    "muted",
                    True,
                )
            )
            l.addWidget(c)

    def history(self):
        l = self.page(
            "История",
            "История тренировок",
            "Откройте тренировку, чтобы перейти к повтору или сравнить его с предыдущей записью.",
        )
        self.sessions(l)
        for file in self.db.path("media", "prefs").parent.glob("*.mkv"):
            if len(file.stem) != 32 or self.db.path("history", file.stem).exists():
                continue
            c, d = box("card", True)
            d.addWidget(
                label(
                    f"Live без отчёта   ·   {file.stat().st_size / 1e6:.1f} МБ",
                    "",
                    True,
                ),
                1,
            )
            d.addWidget(
                button(
                    "Открыть файл",
                    lambda f=file: G.QDesktopServices.openUrl(
                        C.QUrl.fromLocalFile(str(f))
                    ),
                )
            )
            d.addWidget(
                button(
                    "Удалить", lambda k=file.stem: self.remove("media", k, self.history)
                )
            )
            l.addWidget(c)
        l.addStretch()

    def settings(self):
        l = self.page(
            "Настройки",
            "Настройки",
            "Результаты и профили сохраняются только на этом компьютере.",
        )
        c, d = box()
        check = Switch("Показывать скелет на видео")
        check.setChecked(self.prefs["overlay"])

        def save(value):
            self.prefs["overlay"] = value
            self.db.put("settings", self.prefs, "prefs")

        check.toggled.connect(save)
        d.addWidget(check)
        d.addWidget(label(str(self.db.home), "muted", True))
        d.addWidget(
            row(
                button(
                    "Открыть хранилище",
                    lambda: G.QDesktopServices.openUrl(
                        C.QUrl.fromLocalFile(str(self.db.home))
                    ),
                ),
                None,
            )
        )
        l.addWidget(c)
        ram = 0
        if hasattr(os, "sysconf"):
            ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
        disk = shutil.disk_usage(self.db.home).free / 2**30
        c, d = box()
        d.addWidget(label("Проверка компьютера", "h2"))
        for s in (
            f"{platform.system()} {platform.machine()}   ·   логических ядер {os.cpu_count()}",
            f"Оперативная память {ram:.1f} ГБ" if ram else "Объём ОЗУ не определён",
            f"Свободно {disk:.1f} ГБ",
            "Модель позы найдена"
            if (ROOT / "pose.task").is_file()
            else "Отсутствует pose.task",
            "Android по USB доступен для проверки"
            if shutil.which("scrcpy") and shutil.which("adb")
            else "Нет scrcpy или adb. Используйте USB Webcam.",
            f"Версия анализа   {VERSION}",
        ):
            d.addWidget(label(s, "", True))
        if (0 < ram < 7.4) or disk < 3:
            d.addWidget(
                label("Ресурсов может не хватить для длинной тренировки.", "warn")
            )
        d.addWidget(
            label(
                "Ориентир для старта — 8 ГБ ОЗУ, рекомендовано 16. Частота проверяется на реальном потоке в Live.",
                "muted",
                True,
            )
        )
        if (ROOT / "sample.webm").is_file() and (ROOT / "pose.task").is_file():
            d.addWidget(
                row(button("Проверить скорость", self.performance, "primary"), None)
            )
            result = self.prefs.get("speed")
            text = "Проверка на шестисекундном примере 720p. Камера не используется."
            if result:
                q = result["quality"]
                text = (
                    f"Видео 720p   ·   {q['frames']} кадров   ·   чтение {result['decoded_hz']:.1f} кадр/с   ·   полный анализ {q['processed_hz']:.1f} кадр/с. "
                    + (
                        "Для видео 30 кадр/с подробный разбор может занять больше времени, чем запись."
                        if q["processed_hz"] < 30
                        else "На этом файле полный анализ укладывается в длительность записи."
                    )
                    + " Реальная скорость Live зависит от камеры, режима и числа людей."
                )
            self.speed = label(text, "muted", True)
            d.addWidget(self.speed)
        l.addWidget(c)
        l.addStretch()

    def performance(self):
        from ..sport.bench import measure

        def run():
            return measure(
                ROOT / "sample.webm",
                "jacks",
                1,
                progress=lambda *msg: self.pending.append(msg),
                cancel=lambda: self.worker.isInterruptionRequested(),
            )

        def finish(report):
            self.prefs["speed"] = report
            self.db.put("settings", self.prefs, "prefs")
            self.settings()
            self.scroller.ensureWidgetVisible(self.speed)

        self.submit("Проверяю скорость на видеопримере", run, finish, self.settings)

    def guide(self):
        l = self.page("Инструкция", "Как снимать и сравнивать")
        browser = W.QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setHtml((ART / "guide.html").read_text(encoding="utf-8"))
        browser.setMinimumHeight(430)
        l.addWidget(browser, 1)

    def closeEvent(self, event):
        if self.worker:
            self.closing = True
            if self.live:
                self.live.stop.set()
            self.worker.requestInterruption()
            event.ignore()
        else:
            event.accept()


def main():
    tools = ROOT / "tools"
    if tools.is_dir():
        os.environ["PATH"] = str(tools) + os.pathsep + os.environ.get("PATH", "")
    app = W.QApplication(sys.argv)
    app.setStyle("Fusion")
    w = Studio()
    w.show()
    return app.exec()
