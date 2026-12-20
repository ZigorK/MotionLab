"""Локальный имитатор REST только для тестов, без реального телефона."""

import json
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Event, Thread
from time import monotonic, sleep
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from motionlab.external import read_xyz
from motionlab.phyphox import Channel, Phone, mapping, receive


def config():
    return {
        "title": "test",
        "inputs": [
            {"source": kind, "outputs": [{key: prefix + key} for key in "txyz"]}
            for kind, prefix in (("accelerometer", "a"), ("gyroscope", "w"))
        ],
    }


def test_channel_threshold_and_damaged_samples():
    names = mapping(config())["gyroscope"]
    c = Channel(names)
    assert c.query() == dict.fromkeys(names, "full")

    def packet(times, x):
        return {
            k: {"buffer": v}
            for k, v in zip(names, (times, x, times, times), strict=True)
        }

    np.testing.assert_array_equal(
        c.parse(packet([0, 0.01, 0.02], [1, None, 3])),
        [[0, 1, 0, 0], [0.02, 3, 0.02, 0.02]],
    )
    assert c.query()["wx"] == "0.02|wt"
    assert c.parse(packet([0.02, 0.03], [3, 4])).shape == (1, 4)
    assert c.count == 3 and c.invalid == 1 and c.duplicates == 1
    assert c.stats()["rate_hz"] == pytest.approx(2 / 0.03)
    with pytest.raises(ValueError):
        c.parse(packet([0.04, 0.05], [1]))
    with pytest.raises(ValueError):
        c.parse(packet([0.01], [1]))
    with pytest.raises(ValueError):
        mapping({"inputs": [{"source": "linear_acceleration"}]})


def test_address_and_commands():
    assert Phone("192ю168ю0ю8Ж8080").host == "192.168.0.8"
    assert Phone("http://10.1.1.2:8080/").port == 8080
    for url in (
        "http://example.org",
        "192.168.1.4:8080/control",
        "https://10.0.0.1",
        "http://user@10.0.0.1",
        "8.8.8.8",
    ):
        with pytest.raises(ValueError):
            Phone(url)
    with pytest.raises(ValueError):
        Phone("127.0.0.1").control("clear")


@pytest.fixture
def local_phone():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            s = self.server
            s.visits.append(self.path)
            query = urlsplit(self.path)
            params = parse_qs(query.query)
            if query.path == "/config":
                data = config()
            elif query.path == "/time":
                data = s.events
            elif query.path == "/control":
                command = params["cmd"][0]
                s.active = command == "start"
                s.events.append(
                    {
                        "event": "START" if s.active else "PAUSE",
                        "experimentTime": s.count / 100,
                        "systemTime": 100 + s.count / 100,
                    }
                )
                data = {"result": True}
            else:
                if s.active:
                    s.count += 4
                buf = {}
                for kind, names in mapping(config()).items():
                    for j, k in enumerate(names):
                        v = params[k][0]
                        rows = [
                            n
                            for n in range(s.count)
                            if v == "full" or n / 100 > float(v.split("|")[0])
                        ]
                        buf[k] = {
                            "buffer": [
                                n / 100
                                if j == 0
                                else (9.81 if j == 3 and kind == "accelerometer" else 0)
                                for n in rows
                            ]
                        }
                data = {
                    "status": {"session": s.session, "measuring": s.active},
                    "buffer": buf,
                }
            raw = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.visits = []
    server.events = []
    server.session = "a"
    server.active = False
    server.count = 0
    server.url = f"http://127.0.0.1:{server.server_port}"
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_pause_splits_hardware_time(local_phone, tmp_path):
    stop = Event()
    cmds = deque(["start"])
    seen = []

    def on_packet(p):
        seen.append(p["root"])
        if len(seen) == 2:
            cmds.append("stop")
        if len(seen) == 3:
            cmds.append("start")
        if len(seen) >= 4:
            stop.set()

    receive(Phone(local_phone.url), tmp_path / "a", stop, on_packet, cmds)
    first = read_xyz(tmp_path / "a" / "accelerometer.csv")
    second = read_xyz(tmp_path / "a-02" / "gyroscope.csv")
    assert len(first) == 8 and first[-1, 0] < second[0, 0]
    assert np.all(first[:, 3] == 9.81)
    assert any("%7Cwt" in p for p in local_phone.visits)
    assert not any("clear" in p for p in local_phone.visits)
    assert not json.loads((tmp_path / "a" / "phyphox.json").read_text())[
        "aligned_to_camera"
    ]


def test_session_change_keeps_first_measurements(tmp_path, local_phone):
    changed = []

    def notify(p):
        local_phone.session = "b"
        changed.append(p)

    with pytest.raises(ValueError, match="Смена"):
        receive(
            Phone(local_phone.url), tmp_path / "a", Event(), notify, deque(["start"])
        )
    assert len(changed) == 1
    assert len(read_xyz(tmp_path / "a" / "gyroscope.csv")) == 4
    assert "error" in json.loads((tmp_path / "a" / "phyphox.json").read_text())


def test_qt_phone_while_running_arm(local_phone, tmp_path, monkeypatch):
    from motionlab.gui import W, Window

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication.instance() or W.QApplication([])
    w = Window()
    w.show()
    panel = w.phone

    def wait(done):
        start = monotonic()
        while not done():
            app.processEvents()
            sleep(0.01)
            assert monotonic() - start < 10, panel.status.text()

    try:
        w.open_phone()
        assert w.tabs.currentWidget() is panel
        panel.address.setText(local_phone.url)
        panel.connect_button.click()
        wait(panel.begin.isEnabled)
        assert not local_phone.active
        panel.begin.click()
        wait(lambda: panel.end.isEnabled() and len(panel.history["accelerometer"]) >= 8)
        panel.sensor.setCurrentIndex(1)
        assert len(panel.lines[0].getData()[0]) >= 8
        w.scene.setCurrentIndex(5)
        w.duration.setValue(1)
        w.launch()
        wait(lambda: w.start.isEnabled() and w.last_root)
        assert w.tabs.currentWidget() is panel
        assert panel.worker.isRunning() and len(w.targets) > 1
        from pathlib import Path

        settings = json.loads((Path(w.last_root) / "settings.json").read_text())
        assert settings["phyphox_run"] == panel.current["root"]
        panel.end.click()
        wait(lambda: panel.current and not panel.current["measuring"])
        panel.disconnect_button.click()
        wait(panel.connect_button.isEnabled)
        assert not local_phone.active
        assert panel.worker.root.joinpath("accelerometer.csv").exists()
    finally:
        panel.shutdown()
        wait(lambda: not panel.worker.isRunning() and w.start.isEnabled())
        w.close()


def test_connect_to_paused_experiment_reads_only_last_run(local_phone, tmp_path):
    local_phone.count = 20
    local_phone.events = [
        {"event": "START", "experimentTime": 0, "systemTime": 1},
        {"event": "PAUSE", "experimentTime": 0.095, "systemTime": 1.095},
        {"event": "START", "experimentTime": 0.095, "systemTime": 11.095},
        {"event": "PAUSE", "experimentTime": 0.195, "systemTime": 11.195},
    ]
    stop = Event()
    receive(Phone(local_phone.url), tmp_path / "a", stop, lambda _: stop.set(), deque())
    rows = read_xyz(tmp_path / "a" / "accelerometer.csv")
    assert len(rows) == 10 and rows[0, 0] == 0.1
    assert not any(p.startswith("/control") for p in local_phone.visits)


def test_lost_link_closes_the_csv(local_phone, tmp_path):
    client = Phone(local_phone.url)

    def disconnect(_):
        client.port = 0
        client.get = lambda path: (_ for _ in ()).throw(ConnectionError("Отключено"))

    with pytest.raises(ConnectionError):
        receive(client, tmp_path / "p", Event(), disconnect, deque(["start"]))
    assert len(read_xyz(tmp_path / "p" / "accelerometer.csv")) == 4
