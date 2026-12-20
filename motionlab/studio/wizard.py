"""Последовательность выбора упражнения, команды, источника и проверки."""

from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np

from ..sport import ROOT
from ..sport.catalog import CATALOG, choices
from ..sport.devices import android_list, connect, ordered, sources
from ..sport.live import Live
from ..sport.motion import standard
from ..sport.people import Athlete
from ..sport.pipeline import analyze, reference, scan
from ..sport.video import inspect
from .player import Cut, Screen, render
from .widgets import sport_intro, Switch, W, box, button, combo, label, row

FILTER = "Видео (*.mp4 *.mov *.avi *.mkv *.webm *.mpg *.MP4 *.MOV *.AVI *.MKV *.WEBM);;MP4 (*.mp4 *.MP4);;MOV (*.mov *.MOV);;AVI (*.avi *.AVI);;MKV (*.mkv *.MKV);;WebM (*.webm *.WEBM);;Все файлы (*)"


class Wizard:
    def __init__(self, w, kind):
        self.w, self.kind, self.db = w, kind, w.db
        self.tab = {
            "video": "Анализ видео",
            "live": "Live-тренировка",
            "reference": "Эталоны",
        }[kind]
        self.ex = "jab"
        self.people = [Athlete()]
        self.keys = [None]
        self.clip = None
        self.ref = None
        self.stats = None
        self.key = None
        self.own = False
        self.devs = []
        self.title = ""

    def page(self, step, title):
        return self.w.page(
            self.tab,
            title,
            f"{self.tab}     /     Шаг {step}     ·     "
            + ("Выбор упражнения" if step == 1 else CATALOG[self.ex].name),
        )

    def select(self):
        l = self.page(1, "Что будем разбирать?")
        c, d = box()
        sports = combo(list(dict.fromkeys(x.sport for x in CATALOG.values())))
        sports.setCurrentText(CATALOG[self.ex].sport)
        exercise = combo()
        count = combo()
        notes = label("", "muted", True)

        def refresh():
            ex = exercise.currentData()
            if not ex:
                return
            cfg = CATALOG[ex]
            count.clear()
            for n in cfg.counts:
                count.addItem("Один спортсмен" if n == 1 else "Два спортсмена", n)
            if len(self.people) == 2 and count.count() == 2:
                count.setCurrentIndex(1)
            count.setEnabled(count.count() > 1)
            notes.setText(
                cfg.view
                + f"   От {cfg.min_fps} кадр/с, желательно {cfg.recommend} кадр/с. "
                + (
                    (
                        "Для пары нужен свой видеоэталон с двумя участниками."
                        if not choices(ex, 2)
                        else "Для синхронного задания выберите двух спортсменов."
                    )
                    if count.count() > 1
                    else "Разбираем по одному спортсмену за раз."
                )
            )

        def populate():
            exercise.clear()
            for key, meta in CATALOG.items():
                if meta.sport == sports.currentText():
                    exercise.addItem(meta.name, key)
            idx = exercise.findData(self.ex)
            if idx >= 0:
                exercise.setCurrentIndex(idx)
            refresh()

        sports.currentIndexChanged.connect(populate)
        exercise.currentIndexChanged.connect(refresh)
        populate()
        for title, it in [
            ("Вид спорта", sports),
            ("Упражнение", exercise),
            ("Количество участников", count),
        ]:
            d.addWidget(label(title, "tag"))
            d.addWidget(it)
        d.addWidget(notes)

        def proceed():
            self.configure(exercise.currentData(), count.currentData())

        l.addWidget(c)
        l.addWidget(row(None, button("Выбрать участников  →", proceed, "primary")))
        l.addStretch()

    def configure(self, ex, n):
        if n not in CATALOG[ex].counts:
            raise ValueError("Проверьте число участников")
        self.ex = ex
        self.clip = self.ref = None
        if self.kind != "reference":
            self.w.prefs["exercise"] = ex
            if not any(self.keys):
                self.keys = self.w.prefs.get("team" + str(n), [])
        available = {r["id"]: r for r in self.db.items("profiles")}
        self.keys = [
            k if k in available else None for k in (self.keys + [None] * n)[:n]
        ]
        self.people = [
            Athlete.load(available[k]) if k else Athlete() for k in self.keys
        ]
        self.team()

    def team(self):
        l = self.page(2, "Кто в кадре?")
        l.addWidget(sport_intro(CATALOG[self.ex]))
        profiles = self.db.items("profiles")
        boxes = []

        def remember():
            for i, (sel, stance) in enumerate(boxes):
                self.keys[i] = sel.currentData()
                a = (
                    Athlete.load(self.db.get("profiles", self.keys[i]))
                    if self.keys[i]
                    else Athlete(
                        name="Гость " + ("AB"[i] if len(self.people) > 1 else "")
                    )
                )
                a.stance = stance.currentText()
                self.people[i] = a

        for i, k in enumerate(self.keys):
            c, d = box()
            sel = combo(
                [("Без профиля", None)] + [(r["name"], r["id"]) for r in profiles]
            )
            sel.setCurrentIndex(max(0, sel.findData(k)))
            stance = combo(["Левая впереди", "Правая впереди"])
            stance.setCurrentText(self.people[i].stance)

            def change(idx, s=sel, b=stance):
                if s.currentData():
                    b.setCurrentText(self.db.get("profiles", s.currentData())["stance"])

            sel.currentIndexChanged.connect(change)
            boxes.append((sel, stance))

            def new(j=i):
                remember()

                def created(key):
                    self.keys[j] = key
                    self.people[j] = Athlete.load(self.db.get("profiles", key))
                    self.team()

                self.w.edit(then=created)

            d.addWidget(
                label(
                    "Спортсмен " + "AB"[i]
                    if len(self.keys) > 1
                    else "Профиль спортсмена",
                    "h2",
                )
            )
            d.addWidget(row((sel, 1), button("Создать профиль", new)))
            if CATALOG[self.ex].sport == "Бокс":
                d.addWidget(row("Какая рука впереди?", (stance, 1)))
                d.addWidget(
                    label(
                        "Для джеба анализируем переднюю руку, для кросса — заднюю. Укажите сторону самого спортсмена.",
                        "muted",
                        True,
                    )
                )
            l.addWidget(c)
        if len(boxes) == 2:
            l.addWidget(
                label(
                    "В начале A слева на экране, B справа. Оба должны быть видны целиком, без перекрытий. Роли можно поменять."
                    + (
                        " Для калистеники понадобится собственный эталон с двумя спортсменами."
                        if not choices(self.ex, 2)
                        else ""
                    ),
                    "good",
                    True,
                )
            )

        def go():
            remember()
            if len(self.keys) == 2 and self.keys[0] and self.keys[0] == self.keys[1]:
                return self.w.warn("Выберите разные профили.")
            if self.kind != "reference":
                self.w.prefs["team" + str(len(self.keys))] = self.keys.copy()
                self.db.put("settings", self.w.prefs, "prefs")
            self.source()

        l.addWidget(
            row(
                button(
                    "Назад",
                    self.parent_flow.choose_ref
                    if hasattr(self, "parent_flow")
                    else self.select,
                ),
                None,
                button("К источнику  →", go, "primary"),
            )
        )
        l.addStretch()

    def source(self):
        if self.kind == "live":
            return self.devices()
        l = self.page(
            3, "Видео образца" if self.kind == "reference" else "Выберите видео"
        )
        c, d = box()
        l.addWidget(sport_intro(CATALOG[self.ex]))
        d.addWidget(
            label(
                "MP4, MOV, AVI, MKV, WebM. В окне просмотра задайте начало и конец. Выберите отрезок, где виден весь повтор, включая возврат.",
                "muted",
                True,
            )
        )
        if self.clip:
            d.addWidget(label(Path(self.clip.path).name, "", True))
        d.addWidget(row(button("Открыть файл", self.pick, "primary"), None))
        l.addWidget(c)
        l.addWidget(row(button("Назад", self.team), None))
        l.addStretch()

    def pick(self):
        path, _ = W.QFileDialog.getOpenFileName(self.w, "Выберите видео", "", FILTER)
        if not path:
            return

        def show(clip):
            d = Cut(self.w, clip, len(self.people) == 2)
            if not d.exec():
                return self.source()
            self.clip, self.opts = clip, d.options()
            if self.kind == "reference":
                return self.make_ref()
            self.choose_ref()

        self.w.submit("Проверяю видео", lambda: inspect(path), show, self.source)

    def choose_ref(self):
        l = self.page(4, "С чем сравнить?")
        c, d = box()
        l.addWidget(sport_intro(CATALOG[self.ex]))
        n = len(self.people)
        refs = combo()
        for k, name in choices(self.ex, n):
            refs.addItem("Демо   ·   " + name, k)
        for r in self.db.items("references"):
            if r["ex"] == self.ex and r["count"] == n:
                refs.addItem("Мой образец   ·   " + r["meta"]["name"], r["id"])
        if self.ref:
            idx = refs.findData(self.ref.get("id", self.ref["meta"].get("key")))
            if idx >= 0:
                refs.setCurrentIndex(idx)
        if refs.count():
            d.addWidget(refs)
        else:
            d.addWidget(
                label(
                    "Для этой пары пока нет образца. Добавьте видео с двумя участниками.",
                    "warn",
                    True,
                )
            )
        d.addWidget(
            label(
                "Для персонального сравнения используйте запись тренера с того же ракурса.",
                "muted",
                True,
            )
        )

        provenance = label("", "muted", True)
        d.addWidget(provenance)

        def describe():
            from ..sport.catalog import builtin

            key = refs.currentData()
            if not key:
                provenance.hide()
            elif len(key) != 32:
                provenance.setText(builtin(self.ex, n, key)[3]["note"])
            else:
                item = self.db.get("references", key)
                provenance.setText(
                    item["meta"]["note"]
                    if item.get("quality", {}).get("front")
                    else "Ваш видеоэталон. Проверьте ракурс и порядок участников."
                )

        refs.currentIndexChanged.connect(describe)
        describe()

        def choose():
            k = refs.currentData()
            self.ref = (
                self.db.get("references", k)
                if len(k) == 32
                else standard(self.ex, n, k)
            )

        def watch():
            choose()
            self.w.watch(
                self.ex,
                n,
                self.ref["meta"].get("key"),
                self.ref if self.ref.get("id") else None,
            )

        def upload():
            other = Wizard(self.w, "reference")
            other.ex = self.ex
            other.keys = [None] * n
            other.people = [Athlete() for _ in range(n)]
            other.parent_flow = self
            other.team()

        actions = [button("Смотреть", watch)] if refs.count() else []
        d.addWidget(row(*actions, button("Добавить свой эталон", upload), None))
        l.addWidget(c)

        def go():
            choose()
            if self.kind == "live":
                self.preview()
            else:
                self.process()

        proceed = button("Проверить съёмку  →", go, "primary")
        proceed.setEnabled(refs.count() > 0)
        l.addWidget(row(button("Назад", self.source), None, proceed))
        l.addStretch()

    def make_ref(self):
        name, ok = W.QInputDialog.getText(
            self.w,
            "Новый образец",
            "Название в библиотеке",
            text=Path(self.clip.path).stem,
        )
        if not ok or not name.strip():
            return self.source()
        self.title = name.strip()
        self.process()

    def sample(self):
        self.ex = "jacks"
        self.people = [Athlete(name="Видео-пример")]
        self.ref = standard(self.ex, 1)
        self.clip = inspect(ROOT / "sample.webm")
        self.opts = {}
        self.process()

    def process(self):
        def work():
            return scan(
                self.clip,
                self.ex,
                self.people,
                **self.opts,
                template=self.kind == "reference",
                front_fallback=self.kind == "reference"
                or bool(self.ref and self.ref.get("quality", {}).get("front")),
                progress=lambda *msg: self.w.pending.append(msg),
                cancel=lambda: self.w.worker.isInterruptionRequested(),
            )

        self.w.submit(
            "Проверяю качество и нахожу движения", work, self.confirm, self.source
        )

    def confirm(self, cap):
        self.cap = cap
        q = cap.quality
        l = self.page(5, "Проверка съёмки")
        c, d = box()
        d.addWidget(
            label(
                f"{q['frames']} кадров    ·    {q['fps']:.1f} кадр/с    ·    {self.clip.width} × {self.clip.height}",
                "h2",
            )
        )
        d.addWidget(
            label(
                "Доля пригодных кадров    "
                + "    ".join(
                    f"{'AB'[i]}   {v:.0%}" for i, v in enumerate(q["coverage"])
                ),
                "good" if q["ok"] else "warn",
                True,
            )
        )
        if q["warnings"] or q["problems"]:
            d.addWidget(label("\n".join(q["warnings"] + q["problems"]), "muted", True))
        if self.kind != "reference":
            d.addWidget(label("Образец   ·   " + self.ref["meta"]["name"], "", True))
        l.addWidget(c)
        valid = np.where((cap.poses[:, :, 11, 3] > 0).all(axis=1))[0]
        if len(valid):
            from .player import Player, Track

            player = Player(
                Track(self.clip, (cap.t, cap.poses), cap.clip["mirror"]),
                cap.t[0],
                cap.t[-1],
            )
            player.seek(cap.t[valid[len(valid) // 2]])
            l.addWidget(player, 1)
        if len(self.people) == 2:
            l.addWidget(
                label(
                    "Проверьте подписи и порядок A и B. Для смены ролей нажмите «Поменять A и B».",
                    "muted",
                    True,
                )
            )

        def swap():
            cap.poses = cap.poses[:, ::-1].copy()
            if cap.observed is not None:
                cap.observed = cap.observed[:, ::-1].copy()
            cap.clip["swap"] = not cap.clip["swap"]
            q["coverage"].reverse()
            q["problems"] = [
                s.translate(str.maketrans("AB", "BA"))
                if s.startswith(("A ·", "B ·"))
                else s
                for s in q["problems"]
            ]
            self.confirm(cap)

        go = button(
            "Сохранить эталон" if self.kind == "reference" else "Получить разбор",
            self.finish,
            "primary",
        )
        go.setEnabled(q["ok"])
        if not q["ok"]:
            l.addWidget(
                label(
                    "Анализ недоступен. Проверьте число людей и повторите съёмку либо выберите другой фрагмент.",
                    "warn",
                    True,
                )
            )
        l.addWidget(
            row(
                button("Другой источник", self.source),
                *([button("Поменять A и B", swap)] if len(self.people) == 2 else []),
                None,
                go,
            )
        )

    def finish(self):
        from .results import Results

        key = self.key or uuid4().hex

        def compute():
            if self.kind == "reference":
                return reference(self.cap, self.ex, self.people, self.title)
            result = analyze(self.cap, self.ex, self.people, self.ref)
            result["live"] = self.stats
            return result

        def save(data):
            group = "references" if self.kind == "reference" else "history"
            self.cap.save(self.db.path("tracks", key))
            data["id"] = self.db.put(group, data, key)
            if group == "references":
                if hasattr(self, "parent_flow"):
                    self.parent_flow.ref = data
                    self.parent_flow.choose_ref()
                else:
                    self.w.library()
            else:
                Results(self.w, data)

        self.w.submit(
            "Сопоставляю повторы", compute, save, lambda: self.confirm(self.cap)
        )

    def devices(self):
        l = self.page(3, "Подключите внешнюю камеру")
        c, d = box()
        d.addWidget(
            label(
                "1   Подключите USB-камеру или включите на телефоне режим «Веб-камера». Нажмите «Найти USB».",
                "",
                True,
            )
        )
        d.addWidget(
            label(
                "2   Если этого режима нет, на Android 12+ включите USB-отладку, подтвердите подключение и нажмите «Найти Android». Камера откроется только после выбора образца.",
                "",
                True,
            )
        )

        def find(is_android):
            def found(devs):
                self.devs = devs
                self.devices()
                if not devs:
                    self.w.warn(
                        "Нет доступных устройств. Проверьте кабель и доступ к камере."
                    )

            self.w.submit(
                "Получаю режимы камеры",
                android_list if is_android else sources,
                found,
                self.devices,
            )

        d.addWidget(
            row(
                button("Найти USB", lambda: find(False)),
                button("Найти Android", lambda: find(True)),
                None,
            )
        )
        sel = combo(
            [("Выберите внешнюю камеру", None)]
            + [(n, (dev, modes)) for dev, n, modes in self.devs]
        )
        modes = combo()
        modes.setEnabled(False)
        modes.setPlaceholderText("Сначала выберите камеру")

        def fill():
            modes.clear()
            if sel.currentData():
                for m in ordered(sel.currentData()[1], CATALOG[self.ex].recommend):
                    modes.addItem(m.label(), m)
            modes.setEnabled(modes.count() > 0)
            if modes.count():
                modes.setCurrentIndex(0)

        sel.currentIndexChanged.connect(fill)
        d.addWidget(sel)
        d.addWidget(modes)
        d.addWidget(
            label(
                "Первый режим в списке рекомендован по заявленным возможностям. Фактическую частоту проверим на потоке. Встроенная камера может быть в списке USB — выберите внешнюю.",
                "muted",
                True,
            )
        )
        swap = Switch("Спортсмен A справа, B слева")
        if len(self.people) == 2:
            d.addWidget(swap)
        mirror = Switch("Исправить зеркальное изображение")
        d.addWidget(mirror)
        l.addWidget(c)

        def go():
            if not modes.currentData():
                return self.w.warn("Сначала найдите и выберите устройство.")
            self.device, self.mode = sel.currentData()[0], modes.currentData()
            self.swap, self.mirror = swap.isChecked(), mirror.isChecked()
            self.choose_ref()

        next_step = button("К образцу  →", go, "primary")
        next_step.setEnabled(False)
        modes.currentIndexChanged.connect(
            lambda _: next_step.setEnabled(modes.currentData() is not None)
        )
        l.addWidget(row(button("Назад", self.team), None, next_step))
        l.addStretch()

    def preview(self):
        l = self.page(5, "Проверьте положение в кадре")
        l.addWidget(
            label(
                CATALOG[self.ex].view
                + " После старта видео без звука сохранится локально. Полный разбор — после остановки.",
                "muted",
                True,
            )
        )
        self.view = Screen("Подключаю камеру…")
        self.view.setMinimumHeight(265)
        l.addWidget(self.view, 1)
        self.hint = label("Встаньте в кадр", "good", True)
        self.rates = label("", "muted", True)
        l.addWidget(self.hint)
        l.addWidget(self.rates)
        self.key = uuid4().hex
        path = self.db.path("media", self.key)
        live = Live(
            lambda: connect(self.device, self.mode),
            path,
            self.mode.fps,
            self.ex,
            self.people,
            self.ref,
            self.swap,
            self.mirror,
        )
        self.w.live = live
        self.overlay = Switch("Скелет")
        self.overlay.setChecked(self.w.prefs["overlay"])

        def start():
            try:
                live.start()
            except Exception as exc:
                return self.w.warn(exc)
            self.record.hide()
            self.stop.setText("Остановить и разобрать")

        self.record = button("Начать тренировку", start, "primary")
        self.record.setEnabled(False)

        def stop():
            live.stop.set()
            self.stop.setEnabled(False)
            self.record.setEnabled(False)
            self.hint.setText("Закрываю поток…")

        self.stop = button("Закрыть просмотр", stop, "danger")
        l.addWidget(row(self.overlay, None, self.record, self.stop))

        def ended(stats):
            if not live.recording.is_set():
                return self.devices()
            self.stats = stats
            self.clip = inspect(path)
            self.opts = dict(swap=self.swap)
            self.process()

        self.w.work(live.run, ended, self.devices)

    def update_live(self):
        live = self.w.live
        if not live.output:
            return
        image, pose, issues, warnings, counts, tip, s = live.output.pop()
        self.view.feed(render(image, pose) if self.overlay.isChecked() else image)
        live.ui.append(monotonic())
        self.record.setEnabled(live.ready and not live.stop.is_set())
        default = "Можно начинать" if live.ready else "Проверяю устойчивость позы…"
        if live.recording.is_set():
            default = (
                "Идёт запись   ·   Повторы предварительно "
                + " / ".join(map(str, counts))
                + "   "
                + tip
            )
        self.hint.setText(issues[0] if issues else default)
        discrepancy = ""
        if tuple(s["size"]) != self.mode.size:
            discrepancy = "Устройство изменило разрешение. "
        if len(live.sensor) >= 16 and s["camera_fps"] < 0.9 * s["requested"]:
            discrepancy += "Частота ниже выбранной. "
        self.rates.setText(
            discrepancy
            + f"{s['size'][0]} × {s['size'][1]}   "
            + "   ".join(warnings)
            + f"   Запрос {s['requested']:.2f}   ·   вход {s['camera_fps']:.1f}   ·   декодирование {s['decoded_fps']:.1f}   ·   поза {s['pose_fps']:.1f}   ·   экран {s['ui_fps']:.1f} кадр/с   ·   задержка {s['latency_ms']:.0f} мс   ·   пропуски записи {s['missed_recording']}"
        )
