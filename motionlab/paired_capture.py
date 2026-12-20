"""Два подъёма с камерой V4L2 и Phyphox. Только по явному запуску участника."""

import argparse
import json
import math
import subprocess
import sys
import threading
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import quote

import numpy as np

from .paired import LiveComparison, analyze, direction
from .phyphox import Phone, mapping, receive
from .session import folder


@contextmanager
def camera_mode(device, fixed):
    if not fixed:
        yield
        return
    name = "exposure_dynamic_framerate"
    base = ["v4l2-ctl", "-d", device]
    initial = int(
        subprocess.check_output([*base, "-C", name], text=True).split(":")[-1]
    )
    try:
        subprocess.run([*base, "-c", name + "=0"], check=True)
        yield
    finally:
        subprocess.run([*base, "-c", f"{name}={initial}"], check=True)


def deadline(state):
    """Таймер пробы не сокращает два полных цикла и запас на остановку."""
    if "cue" in state:
        return state["cue"] + state["cycles"] * state["period"] + 2
    if "sent" in state:
        return state["sent"] + 90
    return state["opened"] + 80


def instructions(elapsed):
    phase = elapsed % 12
    angle = 90 * max(0, min(1, phase / 4, (10 - phase) / 4))
    for end, text in (
        (4, "Поднимай вместе с телефоном"),
        (6, "Держи горизонтально"),
        (10, "Плавно опускай"),
        (12, "Рука внизу"),
    ):
        if phase < end:
            return text, math.ceil(end - phase), angle
    raise ValueError("Неверное время")


def orientation(rows, screen):
    x, y, z = np.median(rows[-20:, 1:], axis=0)
    return math.degrees(math.atan2(direction(screen) * x, y)), float(z)


def record_phone(phone, root, state, stop, tilt, live=None):
    try:
        channels = mapping(phone.get("/config"))
        if set(channels) != {"accelerometer", "gyroscope"}:
            raise ValueError("Откройте опыт с акселерометром и гироскопом")
        query = "/get?" + quote(channels["accelerometer"][0], safe="")
        if phone.get(query)["status"]["measuring"]:
            raise ValueError("Остановите измерение Phyphox перед запуском")
        old = phone.get("/time")
        if stop.is_set():
            return
        state["sent"] = monotonic()
        phone.control("start")
        state["ack"] = monotonic()
        for _ in range(20):
            events = phone.get("/time")
            if len(events) > len(old) and events[-1]["event"] == "START":
                state["confirmed"] = monotonic()
                break
            sleep(0.025)
        else:
            raise ValueError("Phyphox не подтвердил старт")

        def packet(pkt):
            if not pkt["measuring"] or pkt["root"] != str(root):
                raise ValueError("Измерение остановилось или изменилось")
            if live is not None:
                offset = (state["sent"] + state["confirmed"]) / 2 - events[-1][
                    "experimentTime"
                ]
                live.add_phone(pkt["rows"]["gyroscope"], offset)
            rows = pkt["rows"]["accelerometer"]
            if len(rows):
                tilt.append((monotonic(), *orientation(rows, state["screen"])))

        receive(phone, root, stop, packet, deque())
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        state["error"] = str(exc)
    finally:
        if "sent" in state:
            state["stopped"] = False
            for _ in range(2):
                try:
                    state["stop_sent"] = monotonic()
                    phone.control("stop")
                    state["stop_ack"] = monotonic()
                    sleep(0.12)
                    if not phone.get(query)["status"]["measuring"]:
                        state["stopped"] = True
                        break
                except (OSError, ValueError, KeyError):
                    continue


def run(phone, device, screen, fixed):
    from .gui import C, G, W, Window
    from .guided import banner
    from .paired_view import live_text

    app = W.QApplication.instance()
    w = Window()
    w.scene.setCurrentIndex(6)
    w.source.setCurrentText(device)
    w.size.setCurrentIndex(2)
    live = LiveComparison(screen, w.config().profile.fs)

    def send(frame):
        live.add_model(frame[2], frame[3])
        w.queue.append(frame)

    w.motion_sink = send
    box, label, hint = banner("lift")
    score_line = W.QLabel("Угол предплечья и телефона   •   цель 90 %")
    score_line.setStyleSheet("font-size:20px;font-weight:bold;color:#ffdf91")
    score_line.setAlignment(C.Qt.AlignCenter)
    score_line.setWordWrap(True)
    hint.parentWidget().layout().itemAt(1).layout().addWidget(score_line)
    next_update = 0.0
    w.centralWidget().layout().insertWidget(0, box)
    pic = W.QLabel()
    box.layout().addWidget(pic)

    def show_phone(deg):
        pix = G.QPixmap(150, 145)
        pix.fill(C.Qt.transparent)
        painter = G.QPainter(pix)
        painter.setRenderHint(G.QPainter.Antialiasing)
        painter.translate(75, 72)
        painter.rotate(deg)
        painter.setPen(G.QPen(G.QColor("#ffcc72"), 5))
        painter.setBrush(G.QColor("#102234"))
        painter.drawRoundedRect(-28, -58, 56, 116, 7, 7)
        painter.drawLine(-10, -49, 10, -49)
        painter.end()
        pic.setPixmap(pix)

    show_phone(0)
    root = folder()
    stop = threading.Event()
    state = {
        "cycles": 2,
        "period": 12,
        "rise": 4,
        "plateau": 2,
        "phone": str(root),
        "opened": monotonic(),
        "screen": screen,
        "fixed_fps_requested": fixed,
    }
    tilt = deque(maxlen=6)
    worker = threading.Thread(
        target=record_phone, args=(phone, root, state, stop, tilt, live)
    )
    side = "экран к себе" if screen == "person" else "экран к ноутбуку"

    def check():
        nonlocal next_update
        now = monotonic()
        if w.worker is None or not w.worker.isRunning():
            stop.set()
            w.close()
            return
        if now >= deadline(state) or "error" in state:
            stop.set()
            w.stop()
            return
        a = list(w.targets)[-12:]
        if worker.ident is None:
            label.setText("Встань в кадр • правая рука внизу")
            hint.setText(f"Телефон вдоль руки, верх к локтю, {side}")
            if sum(abs(v[1]) < 0.7 and abs(v[2]) < 0.9 for v in a) >= 8:
                worker.start()
            return
        if not tilt:
            label.setText("Подключаю датчики • рука внизу")
            return
        observed = tuple(tilt)
        last, theta, _ = observed[-1]
        if now - last > 3:
            state["error"] = "Нет свежих данных Phyphox"
            return
        if "cue" not in state:
            high = "up" not in state
            want = 90 if high else 0
            show_phone(want)
            ok = (
                now - last < 1
                and len(observed) >= 2
                and all(
                    abs(ang - want) < 24 and abs(az) < 5.9
                    for _, ang, az in observed[-2:]
                )
            )
            visible = (
                bool(a)
                and math.isfinite(a[-1][2])
                and (a[-1][1] < -1 if high else abs(a[-1][1]) < 0.7)
            )
            label.setText(
                "ПРОБА • подними вправо, телефон горизонтально"
                if high
                else "Опусти руку • телефон вертикально"
            )
            hint.setText(
                f"Телефон {theta:.0f}° / цель {want}° • {side}, верх к локтю • "
                + ("рука видна" if visible else "проверь позу руки")
            )
            if ok and visible:
                if high:
                    state["up"] = now
                else:
                    state["cue"] = now + 4
            return
        x = now - state["cue"]
        if x < 0:
            label.setText(f"Рука внизу • до начала {math.ceil(-x)}")
        elif x < 24:
            if now >= next_update:
                next_update = now + 0.25
                try:
                    score_line.setText(
                        live_text(live.estimate(state["cue"] + 12 * int(x // 12), now))
                    )
                except ValueError as exc:
                    score_line.setText(str(exc))
            title, seconds, want = instructions(x)
            show_phone(want)
            hint.setText(
                f"Телефон {theta:.0f}° / образец {want:.0f}° • {side}, верх к локтю"
            )
            label.setText(f"{1 + int(x // 12)} / 2   {title}   •   {seconds}")
        else:
            label.setText("Рука внизу • завершаю запись")
            score_line.setText("Сохраняю измерения…")

    w.showMaximized()
    w.launch()
    for part in (w.controls, w.tabs, w.angle, w.axis, w.start, w.pause):
        part.hide()
    timer = C.QTimer()
    timer.timeout.connect(check)
    timer.start(60)
    try:
        app.exec()
    finally:
        timer.stop()
        stop.set()
        if worker.ident is not None:
            worker.join()
    if state.get("stopped") is False:
        print("Проверьте остановку на телефоне", file=sys.stderr)
    if w.last_root:
        state["camera"] = w.last_root
        (Path(w.last_root) / "pilot.json").write_text(json.dumps(state, indent=2))
        print(w.last_root, root)
    if state.get("stopped") is False:
        raise ValueError(
            "Не удалось подтвердить остановку. Проверьте Phyphox на телефоне."
        )
    if state.get("error"):
        raise ValueError(state["error"])
    if w.last_root and state.get("cue") and state.get("stopped"):
        return w.last_root
    raise ValueError(
        "Нет записи с началом циклов. Проверьте камеру и положение руки. "
        + w.statusBar().currentMessage()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address")
    parser.add_argument("device", type=Path)
    parser.add_argument("--screen", required=True, choices=["person", "camera"])
    parser.add_argument("--fixed-fps", action="store_true")
    args = parser.parse_args()
    from PySide6 import QtWidgets as W

    from .paired_view import ResultDialog

    app = W.QApplication(sys.argv[:1])
    try:
        if not args.device.is_char_device() or not args.device.name.startswith("video"):
            raise ValueError("Нужен узел видеозахвата V4L2")
        with camera_mode(str(args.device), args.fixed_fps):
            path = run(
                Phone(args.address), str(args.device), args.screen, args.fixed_fps
            )
        report = analyze(path)
        print(report)
        ResultDialog(Path(path) / f"paired-{args.screen}.json").exec()
    except (
        ValueError,
        KeyError,
        OSError,
        IndexError,
        subprocess.CalledProcessError,
    ) as exc:
        W.QMessageBox.warning(None, "Совместный опыт не завершён", str(exc))
        sys.exit(1)
