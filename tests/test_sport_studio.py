from time import monotonic, sleep

import pytest

from motionlab.sport import ROOT
from motionlab.sport.store import Store
from motionlab.studio.app import Studio, W


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication.instance() or W.QApplication([])
    w = Studio(Store(tmp_path))
    w.show()

    def wait():
        t = monotonic()
        while w.worker and monotonic() - t < 65:
            app.processEvents()
            sleep(0.01)
        assert not w.worker
        for _ in range(10):
            app.processEvents()

    yield w, wait
    w.close()
    wait()


def click(w, text):
    target = next(
        b for b in w.canvas.findChildren(W.QPushButton) if b.text().startswith(text)
    )
    assert target.isEnabled()
    target.click()


def test_flow(studio):
    w, wait = studio
    w.nav["Анализ видео"].click()
    picks = w.canvas.findChildren(W.QComboBox)
    picks[0].setCurrentText("Фитнес")
    picks[2].setCurrentIndex(1)
    click(w, "Выбрать участников")
    assert len(w.flow.people) == 2
    click(w, "К источнику")
    assert w.flow.ex == "jacks"
    for tab in [
        "Эталоны",
        "Настройки",
        "Спортсмены",
        "История",
        "Инструкция",
        "Главная",
    ]:
        w.nav[tab].click()
        wait()
        assert w.nav[tab].isChecked()


@pytest.mark.skipif(
    not (ROOT / "sample.webm").exists(),
    reason="Лицензионное видео создаётся scripts/sport_sample.sh",
)
def test_real_pose_to_history(studio):
    w, wait = studio
    click(w, "Разобрать пример")
    wait()
    assert w.flow.cap.quality["ok"], w.message.text()
    click(w, "Получить разбор")
    wait()
    data = w.result.data
    assert len(data["people"][0]) >= 4
    assert w.db.path("tracks", data["id"]).is_file()
    assert w.result.view.other.pose is not None
    w.history()
    click(w, "Открыть")
    assert w.result.data["scores"] == data["scores"]
    w.result.rep.setCurrentIndex(1)
    assert w.result.view.t == data["people"][0][1]["times"][0]
    w.db.remove("history", data["id"])
    assert (
        not w.db.path("tracks", data["id"]).exists() and (ROOT / "sample.webm").exists()
    )


def test_reference_back_preserves_exercise(studio):
    w, wait = studio
    w.begin("video")
    w.flow.ex = "jacks"
    w.flow.choose_ref()
    click(w, "Добавить свой эталон")
    click(w, "Назад")
    click(w, "Добавить свой эталон")
    assert w.flow.ex == "jacks"


@pytest.mark.skipif(not (ROOT / "sample.webm").exists(), reason="Требуется пример")
def test_new_reference_within_workout(studio, monkeypatch):
    from motionlab.studio import wizard

    w, wait = studio
    monkeypatch.setattr(
        W.QFileDialog, "getOpenFileName", lambda *a: (str(ROOT / "sample.webm"), "")
    )
    monkeypatch.setattr(W.QInputDialog, "getText", lambda *a, **kw: ("Контроль", True))
    monkeypatch.setattr(wizard.Cut, "exec", lambda self: 1)
    w.begin("video")
    w.canvas.findChildren(W.QComboBox)[0].setCurrentText("Фитнес")
    click(w, "Выбрать участников")
    click(w, "К источнику")
    click(w, "Открыть файл")
    wait()
    click(w, "Добавить свой эталон")
    click(w, "К источнику")
    click(w, "Открыть файл")
    wait()
    click(w, "Сохранить эталон")
    wait()
    assert w.flow.ref["meta"]["name"] == "Контроль", w.message.text()
    click(w, "Проверить съёмку")
    wait()
    click(w, "Получить разбор")
    wait()
    assert w.result.data["ref_id"] == w.db.items("references")[0]["id"]
    assert w.result.data["scores"][0] > 90
    view = w.result.view
    assert view.other.src and view.other.pose
    times = view.track.pose[0]
    view.seek(times[7])
    click(w, "‹ Кадр")
    assert view.t == times[6]
    click(w, "Кадр ›")
    assert view.t == times[7]


@pytest.mark.skipif(not (ROOT / "sample.webm").exists(), reason="Требуется пример")
def test_settings_measurement(studio):
    w, wait = studio
    w.settings()
    click(w, "Проверить скорость")
    wait()
    assert "180 кадров" in w.speed.text(), w.message.text()
    assert w.db.get("settings", "prefs")["speed"]["quality"]["processed_hz"] > 0
    assert not w.db.items("history")


@pytest.mark.parametrize("number", [1, 2])
def test_simulated_live_buttons_and_reanalysis(studio, monkeypatch, number):
    """Use deterministic projected CMU test poses and an in-memory stream. No hardware."""
    import numpy as np
    from test_sport_pipeline import FakePose, fixture

    from motionlab.camera import Frame
    from motionlab.sport import pipeline
    from motionlab.sport.devices import Mode
    from motionlab.studio import wizard

    w, wait = studio
    p, athletes = fixture(number)
    frame = np.random.default_rng(42).integers(0, 255, (540, 960, 3), dtype=np.uint8)

    class Stream:
        closed = False
        n = 0

        def read(self):
            sleep(0.024)
            self.n += 1
            return Frame(frame, self.n / 30, self.n, {}, monotonic())

        def close(self):
            self.closed = True

    camera = Stream()
    monkeypatch.setattr(pipeline, "Pose", lambda *a, **kw: FakePose(p))
    monkeypatch.setattr(wizard, "connect", lambda *a: camera)

    w.begin("live")
    flow = w.flow
    monkeypatch.setattr(
        wizard,
        "sources",
        lambda: [("in-memory", "Тестовая камера", [Mode((960, 540), 30)])],
    )
    flow.ex, flow.people = "jacks", athletes
    flow.devices()
    click(w, "Найти USB")
    wait()
    w.canvas.findChildren(W.QComboBox)[0].setCurrentIndex(1)
    click(w, "К образцу")
    click(w, "Проверить съёмку")

    def until(fn):
        t = monotonic()
        while not fn() and w.live and monotonic() - t < 15:
            W.QApplication.processEvents()
            sleep(0.008)
        assert fn(), w.message.text()

    live = w.live
    assert not flow.record.isEnabled()
    try:
        until(flow.record.isEnabled)
        assert not live.path.exists()
        click(w, "Начать тренировку")
        until(lambda: live.stats["written"] >= len(p))
        click(w, "Остановить и разобрать")
    finally:
        live.stop.set()
    wait()
    assert camera.closed
    assert flow.cap.quality["ok"], w.message.text()
    if number == 2:
        click(w, "Поменять A и B")
        assert flow.cap.clip["swap"]
        click(w, "Поменять A и B")
    click(w, "Получить разбор")
    wait()
    saved = w.db.items("history")[0]
    assert saved["quality"]["frames"] == saved["live"]["written"]
    assert [len(r) for r in saved["people"]] == [2] * number
    assert len(saved["sync"]) == 2 * (number - 1)
    w.history()
    click(w, "Открыть")
    assert w.result.view.track.src
    assert w.result.data["id"] == saved["id"]


def test_card_keyboard_profile_and_live_settings(studio):
    from motionlab.studio.widgets import SportCard, Switch, C
    from PySide6.QtTest import QTest
    from motionlab.sport.people import Athlete

    w, wait = studio
    w.resize(780, 560)
    wait()
    key = w.db.put("profiles", Athlete(name="Тест", upper=33, forearm=29).data())
    card = next(
        b for b in w.canvas.findChildren(SportCard) if b.text() == "Калистеника"
    )
    QTest.keyClick(card, C.Qt.Key_Space)
    QTest.keyClick(w.pick_exercise, C.Qt.Key_Down)
    assert w.pick_exercise.currentData() == "pullup"
    click(w, "Live-тренировка")
    w.canvas.findChild(W.QComboBox).setCurrentIndex(1)
    click(w, "К источнику")
    assert w.flow.keys == [key] and w.flow.people[0].upper == 33
    assert not w.canvas.findChildren(W.QComboBox)[1].isEnabled()
    toggle = w.canvas.findChild(Switch)
    QTest.keyClick(toggle, C.Qt.Key_Space)
    assert toggle.isChecked()
    w.home()
    click(w, "Анализ видео")
    assert w.flow.ex == "pullup" and w.flow.keys == [key]
    assert w.scroller.horizontalScrollBar().maximum() == 0


def test_overview_legacy_history_and_seek(studio):
    from motionlab.sport.motion import standard, Rep
    from motionlab.sport.compare import evaluate
    from motionlab.sport.advice import annotated
    from motionlab.studio.results import Results
    from dataclasses import replace

    w, wait = studio
    ref = standard("jacks", 1)
    r = Rep.load(ref["people"][0][0])
    x = r.values.copy()
    x[:, 1] -= 22
    reps = [r] + [replace(r, time=r.time + i * 2, values=x) for i in range(1, 20)]
    data = annotated(evaluate("jacks", [reps], ref))
    for rep in data["people"][0]:
        rep.pop("reference_confidence")
        rep.pop("symmetry")
    data.update(
        ex="jacks",
        athletes=ref["athletes"],
        ref=ref["meta"],
        version="sport-1.0",
        date="2026-01-02",
        clip=dict(start=0, stop=42, path="missing", width=720, height=406),
        quality=dict(
            coverage=[1], frames=200, fps=30, max_gap=0.034, warnings=[], problems=[]
        ),
    )
    data["id"] = w.db.put("history", data)
    import numpy as np

    np.savez(
        w.db.path("tracks", data["id"]),
        t=r.time,
        poses=np.zeros((len(r.time), 1, 33, 4)),
    )
    res = Results(w, w.db.items("history")[0])
    wait()
    assert res.details.isHidden()
    assert not any(
        "%" in l.text() for l in w.canvas.findChildren(W.QLabel) if l.isVisible()
    )
    moments = [
        b
        for b in w.canvas.findChildren(W.QPushButton)
        if b.text().startswith("Показать момент")
    ]
    assert len(moments) == 1
    moments[0].click()
    assert res.rep.currentIndex() > 0
    assert res.view.t == res.seq[res.rep.currentIndex()]["metrics"][1]["at"]
    res.expand.click()
    assert res.details.isVisible()


def test_pair_prompt_and_back(studio):
    w, wait = studio
    w.begin("live", "pullup")
    w.canvas.findChildren(W.QComboBox)[2].setCurrentIndex(1)
    click(w, "Выбрать участников")
    assert len(w.flow.people) == 2
    w.flow.choose_ref()
    actions = w.canvas.findChildren(W.QPushButton)
    assert not next(
        b for b in actions if b.text().startswith("Проверить съёмку")
    ).isEnabled()
    click(w, "Добавить свой эталон")
    click(w, "Назад")
    assert w.flow.ex == "pullup"
