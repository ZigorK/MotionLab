"""Общий разбор подхода и синхронный просмотр. Числа раскрываются отдельно."""

from ..sport.catalog import CATALOG, CALISTHENICS
from ..sport.advice import overview, reliable, explain
from .player import Player, Track, from_saved, skeleton
from .widgets import C, W, box, button, clear, combo, label, row


class Results:
    def __init__(self, w, data):
        self.w, self.data = w, data
        w.result = self
        cap = data["clip"]
        ex = data["ex"]
        l = w.page(
            "История",
            CATALOG[ex].name,
            data["date"].replace("T", "   ·   ")
            + "    /    Эталон  ·  "
            + data["ref"]["name"],
            button("Сравнить тренировки", self.compare),
        )
        self.sel = combo(
            [("AB"[i] + "    " + x["name"], i) for i, x in enumerate(data["athletes"])]
        )
        self.rep = combo()
        self.head = label("", "h2", True)
        l.addWidget(self.head)
        l.addWidget(row((self.sel, 1), (self.rep, 1)))
        user = from_saved(cap, w.db, data["id"])
        other = (
            Track(pose=skeleton(ex, len(data["people"]), data["ref"]["key"]))
            if data["ref"].get("key")
            else from_saved(data.get("ref_clip"), w.db, data.get("ref_id"))
        )
        l.addWidget(
            row(
                (label("ВАШЕ ВИДЕО" if user.src else "СОХРАНЁННАЯ ПОЗА", "tag"), 1),
                (
                    label(
                        "ЭТАЛОН   /   " + ("ВИДЕО" if other.src else "ТРАЕКТОРИЯ"),
                        "tag",
                    ),
                    1,
                ),
            )
        )
        self.view = Player(user, cap["start"], cap["stop"], w.prefs["overlay"], other)
        if user.pose is not None:
            self.view.controls.insertWidget(
                1, button("‹ Кадр", lambda: self.view.step(-1))
            )
            self.view.controls.insertWidget(
                2, button("Кадр ›", lambda: self.view.step(1))
            )
        if not other.pose and not other.src:
            self.view.right.msg = "Файл образца недоступен. Сохранены измерения."
            self.view.other = None
        l.addWidget(self.view)
        self.summary = label("", "muted", True)
        l.addWidget(self.summary)
        self.content, self.cards = box("", False, 0, 10)
        l.addWidget(self.content)
        self.expand = button("Подробности анализа   ＋", self.toggle)
        self.expand.setCheckable(True)
        l.addWidget(row(self.expand, None))
        self.details, self.metrics = box()
        self.details.hide()
        l.addWidget(self.details)
        l.addWidget(
            row(
                button("В историю", w.history),
                None,
                button(
                    "Новая тренировка",
                    lambda: w.begin("live" if data.get("live") else "video", ex),
                    "primary",
                ),
            )
        )
        l.addStretch()
        self.sel.currentIndexChanged.connect(self.change)
        self.rep.currentIndexChanged.connect(self.show_rep)
        self.change()

    def change(self):
        i = self.sel.currentIndex()
        self.seq = self.data["people"][i]
        with C.QSignalBlocker(self.rep):
            self.rep.clear()
            for n in range(len(self.seq)):
                self.rep.addItem(f"Повтор {n + 1} из {len(self.seq)}")
            self.rep.setEnabled(bool(self.seq))
            self.rep.setPlaceholderText("Нет полных повторов")
            if self.seq:
                self.rep.setCurrentIndex(0)
        self.expand.setChecked(False)
        self.toggle()
        clear(self.cards)
        self.view.alignments = [r["alignment"] for r in self.seq]
        self.summary.show()
        self.show_rep()
        if not self.seq:
            self.head.setText("Полный повтор не найден")
            self.summary.setText(
                "Запишите движение целиком с возвратом в исходную позу. "
                + CATALOG[self.data["ex"]].view
            )
            return
        sync = (
            self.data["sync"]
            if all(reliable(r) for seq in self.data["people"] for r in seq)
            else []
        )
        tips, good = overview(self.seq, sync, self.data["ex"])
        usable = sum(map(reliable, self.seq))
        verdict = (
            "Недостаточно видимых ориентиров"
            if not usable
            else "Есть отличия от образца"
            if tips
            else "Заметных отклонений нет"
        )
        self.head.setText(f"Полных повторов   {len(self.seq)}    ·    {verdict}")
        warnings = []
        if usable < len(self.seq) or self.data["quality"]["coverage"][i] < 0.85:
            warnings.append(
                "Часть движения плохо видна. Проверьте освещение, отойдите от камеры и оставьте в кадре руки и ноги. Советы даны только по различимым повторам."
            )
        if any(r.get("front") for r in self.seq):
            warnings.append(
                "Ракурсы различаются. Сравнивается только темп опускания и подъёма."
                if self.seq[0]["shape"] is None
                else "Вид спереди. Сравниваются движение плеч и темп. Таз и ноги не оцениваются."
            )
        elif self.data["ex"] in CALISTHENICS and not all(
            r.get("symmetry") for r in self.seq
        ):
            warnings.append(
                "Симметрию удалось проверить не везде. Для этого нужны две отчётливо различимые руки."
            )
        if len(self.data["people"]) == 2:
            warnings.append(
                "Синхронность близка к образцу."
                if sync and not any(s["issue"] for s in sync)
                else (
                    "Синхронность оценить не удалось."
                    if not sync
                    else "Время смены фаз в паре отличается от образца."
                )
            )
        if self.data["ex"] in CALISTHENICS and self.data["ref"].get("key"):
            warnings.append(
                "Темп сравнивается с воспроизведением демо. Для собственного ритма выберите запись тренера."
            )
        self.summary.setText(" ".join(warnings))
        self.summary.setVisible(bool(warnings))
        if tips:
            self.cards.addWidget(label("Что улучшить", "h2"))
            for _, index, m in tips:
                c, d = box()
                d.addWidget(
                    label(f"ПОВТОР {index + 1}   /   " + m["phase"].upper(), "tag")
                )
                d.addWidget(label(m["title"], "h2", True))
                d.addWidget(label(m["reason"], "muted", True))
                d.addWidget(label("Как исправить  ·  " + m["advice"], "", True))
                if self.view.track.src or self.view.track.pose:
                    title = (
                        "Показать момент на видео"
                        if self.view.track.src
                        else "Показать момент на схеме"
                    )
                    d.addWidget(
                        row(
                            button(title, lambda n=index, t=m["at"]: self.seek(t, n)),
                            None,
                        )
                    )
                self.cards.addWidget(c)
        if good and usable == len(self.seq):
            self.cards.addWidget(label("Что получилось хорошо", "h2"))
            self.cards.addWidget(
                label("\n".join("✓   " + v for v in good), "good", True)
            )

    def seek(self, t, index=None):
        if index is not None:
            self.rep.setCurrentIndex(index)
        self.view.pause()
        self.view.seek(t)
        self.w.scroller.verticalScrollBar().setValue(0)

    def show_rep(self):
        r = self.seq[self.rep.currentIndex()] if self.seq else None
        self.view.alignment = r["alignment"] if r else None
        self.seek(r["times"][0] if r else self.data["clip"]["start"])
        if self.expand.isChecked():
            self.report()

    def toggle(self):
        show = self.expand.isChecked()
        self.expand.setText("Подробности анализа   " + ("−" if show else "＋"))
        if show:
            self.report()
        self.details.setVisible(show)

    def report(self):
        clear(self.metrics)
        i = self.sel.currentIndex()
        data = self.data
        q = data["quality"]
        if self.seq:
            r = self.seq[self.rep.currentIndex()]
            self.metrics.addWidget(
                label(
                    f"Среднее {data['scores'][i]:.1f}%   ·   {self.rep.currentText()}   ·   {r['score']:.1f}%\n"
                    + (
                        f"Форма {r['shape']:.1f}%   ·   "
                        if r["shape"] is not None
                        else ""
                    )
                    + f"Темп {r['tempo']:.1f}%   ·   Уверенность позы {r['confidence']:.2f}\n"
                    + "Начало / вершина / конец, с    "
                    + " → ".join(f"{t:.3f}" for t in r["times"]),
                    "",
                    True,
                )
            )
            for m in r["metrics"]:
                explain(m)
                self.metrics.addWidget(
                    row(
                        (
                            label(
                                f"{m['name']}   ·   {m['score']:.0f}%   ·   вес {m['weight']:.0%}\n"
                                + m["evidence"],
                                "muted",
                                True,
                            ),
                            1,
                        ),
                        button(f"{m['at']:.2f} с", lambda t=m["at"]: self.seek(t)),
                    )
                )
            if r.get("angular_speed") is not None:
                self.metrics.addWidget(
                    label(f"Средняя скорость до вершины {r['angular_speed']:.1f} °/с")
                )
            if s := r.get("symmetry"):
                self.metrics.addWidget(
                    label(
                        f"Разница хода плеч до {s['value']:.1f}% длины корпуса",
                        "",
                        True,
                    )
                )
        lines = [
            data["ref"]["note"],
            "Сходство с записью не измеряет спортивное мастерство или точность камеры.",
            f"{q['frames']} кадров   ·   пригодно {q['coverage'][i]:.0%}   ·   {q['fps']:.1f} кадр/с   ·   максимальный интервал {q['max_gap']:.3f} с   ·   {data['version']}",
            *q["warnings"],
            *q["problems"],
        ]
        for s in data["sync"]:
            lines.append(
                f"{s['at']:.2f} с   ·   B − A {s['delta']:+.2f} с   ·   образец {s['target']:+.2f} с. "
                + s["advice"]
            )
        if s := data.get("live"):
            if "camera_fps" in s:
                lines.append(
                    f"Запрос {s['requested']}   ·   вход {s['camera_fps']:.1f}   ·   декодирование {s['decoded_fps']:.1f}   ·   поза {s['pose_fps']:.1f}   ·   экран {s['ui_fps']:.1f} кадр/с   ·   обработка {s['latency_ms']:.0f} мс."
                )
            lines.append(
                f"Записано {s['written']}   ·   потери при записи {s['missed_recording']}   ·   пропуски распознавания {s['missed_inference']}."
            )
        self.metrics.addWidget(label("\n".join(lines), "muted", True))

    def compare(self):
        d = W.QDialog(self.w)
        d.setWindowTitle("Сравнение тренировок")
        d.resize(640, 350)
        l = W.QVBoxLayout(d)
        cur = self.data
        items = [
            x
            for x in self.w.db.items("history")
            if x["ex"] == cur["ex"]
            and x["id"] != cur["id"]
            and len(cur["scores"]) == len(x["scores"])
            and x["ref"].get("key", x.get("ref_id"))
            == cur["ref"].get("key", cur.get("ref_id"))
            and cur["version"] == x["version"]
        ]
        if not items:
            return self.w.warn(
                "Сохраните ещё одну тренировку с тем же упражнением, числом участников и образцом."
            )
        sel = combo(
            [
                (
                    x["date"].replace("T", " ")
                    + "   ·   "
                    + ", ".join(p["name"] for p in x["athletes"]),
                    x,
                )
                for x in items
            ]
        )
        l.addWidget(label("Открытая тренировка относительно выбранной", "h2"))
        l.addWidget(sel)
        msg = label("", "", True)
        l.addWidget(msg)

        def select():
            other = sel.currentData()
            lines = []
            for i, score in enumerate(cur["scores"]):
                prev = other["scores"][i]
                diff = (
                    "Недостаточно данных"
                    if score is None or prev is None
                    else f"{prev:.1f} → {score:.1f}%  ({score - prev:+.1f} п.п.)"
                )
                lines.append(
                    f"{'AB'[i]}   {other['athletes'][i]['name']} → {cur['athletes'][i]['name']}    ·    {diff}    ·    повторов {len(other['people'][i])} → {len(cur['people'][i])}"
                )
            msg.setText("\n\n".join(lines))

        sel.currentIndexChanged.connect(select)
        select()
        l.addWidget(
            label(
                "Убедитесь, что роли, спортсмены и условия съёмки совпадают.",
                "muted",
                True,
            )
        )
        l.addWidget(button("Закрыть", d.accept))
        d.exec()
