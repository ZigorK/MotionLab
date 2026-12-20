import json

import numpy as np
import pytest

from motionlab.paired import analyze, relative, score
from motionlab.paired_capture import camera_mode, deadline, instructions, orientation


def test_preparation_does_not_consume_trials():
    s = {"opened": 0.0, "sent": 3.0, "cycles": 2, "period": 12}
    assert deadline(s) == 93
    s["cue"] = 95.0
    assert deadline(s) == 121
    assert [instructions(t)[2] for t in (0, 2, 4, 5, 8, 10, 12, 16, 23)] == [
        0,
        45,
        90,
        90,
        45,
        0,
        0,
        90,
        0,
    ]


def test_gravity_screen_side():
    for side, x in [("person", 9.81), ("camera", -9.81)]:
        assert orientation(np.array([[0, x, 0, 0]]), side) == (90, 0)
        assert orientation(np.array([[0, 0, 9.81, 0]]), side) == (0, 0)


def test_control_restored_after_exception(monkeypatch):
    commands = []
    monkeypatch.setattr(
        "subprocess.check_output", lambda *a, **k: "exposure_dynamic_framerate: 1"
    )
    monkeypatch.setattr("subprocess.run", lambda args, check: commands.append(args[-1]))
    with pytest.raises(RuntimeError), camera_mode("/dev/video0", True):
        raise RuntimeError
    assert commands == ["exposure_dynamic_framerate=0", "exposure_dynamic_framerate=1"]


def test_relative_constant_on_irregular_grid():
    t = np.array([0, 0.01, 0.024, 0.05, 0.06, 0.12])
    assert np.allclose(
        relative(t, 2 * np.ones_like(t), [0.005, 0.025, 0.060]), [0, 0.04, 0.11]
    )
    with pytest.raises(ValueError):
        relative(t, t, [0.04, 0.12])
    with pytest.raises(ValueError):
        relative(t, t, [-0.01, 0.04])
    assert score(np.array([np.deg2rad(9)]), np.array([0]))["passes_9deg"]


def test_diagnostic_keeps_truncated_cycle_and_checks_sign(tmp_path):
    cam = tmp_path / "camera"
    phone = tmp_path / "phone"
    cam.mkdir()
    phone.mkdir()
    meta = {
        "phone": "runs/phone",
        "cue": 100,
        "sent": 98,
        "confirmed": 98.1,
        "cycles": 2,
        "period": 12,
        "screen": "camera",
        "stopped": True,
    }
    (cam / "pilot.json").write_text(json.dumps(meta))
    (cam / "settings.json").write_text(
        json.dumps(
            {
                "kin": False,
                "right": True,
                "mounts": None,
                "config": {"profile": {"fs": 100}},
            }
        )
    )
    (phone / "phyphox.json").write_text(
        json.dumps({"events": [{"event": "START", "experimentTime": 15}]})
    )
    t = np.arange(2110) / 100
    with (cam / "frames.jsonl").open("w") as f:
        for x in t[::10]:
            f.write(
                json.dumps(
                    {
                        "time": x + 98,
                        "received": x + 98,
                        "sim_s": x,
                        "observed": [True] * 3,
                    }
                )
                + "\n"
            )
    np.savetxt(
        cam / "forearm.csv",
        np.column_stack((t, np.ones(len(t)))),
        delimiter=",",
        header="time_s,calibrated_wy",
        comments="",
    )
    np.savetxt(
        phone / "gyroscope.csv",
        np.column_stack((t + 15, t * 0, t * 0, np.ones(len(t)))),
        delimiter=",",
        header="t,x,y,z",
        comments="",
    )
    first, second = analyze(cam, "person")["cycles"]
    assert first["complete"] and first["metrics"]["rmse_deg"] < 1e-8
    assert not first["original_metrics"]["passes_9deg"]
    assert not second["complete"] and second["assessed_s"] == 6
    assert second["metrics"]["passes_9deg"] is None


def test_remote_stop_on_capture_failure(tmp_path, monkeypatch):
    from threading import Event

    from motionlab import paired_capture

    class Device:
        def __init__(self):
            self.commands = []

        def control(self, command):
            self.commands.append(command)

        def get(self, path):
            if path == "/config":
                return {
                    "inputs": [
                        {"source": k, "outputs": [{a: k + a for a in "txyz"}]}
                        for k in ("accelerometer", "gyroscope")
                    ]
                }
            if path == "/time":
                return [{"event": "START"}] if self.commands else []
            assert path == "/get?accelerometert"
            return {"status": {"measuring": self.commands == ["start"]}}

    def disconnected(*args):
        raise ConnectionError("Оборвалась связь")

    monkeypatch.setattr(paired_capture, "receive", disconnected)
    device, state = Device(), {}
    paired_capture.record_phone(device, tmp_path, state, Event(), [])
    assert state["error"] == "Оборвалась связь"
    assert device.commands == ["start", "stop"] and state["stopped"]


def test_live_gyro_pair_and_no_motion():
    from motionlab.paired import LiveComparison, quality
    from motionlab.paired_view import cycle_text, live_text

    t = np.arange(2401) / 200
    w = np.sin(2 * np.pi * t / 12) * np.pi**2 / 24
    samples = np.zeros((len(t), 55))
    samples[:, 0] = t
    samples[:, 29] = w
    live = LiveComparison("camera", 200)
    live.add_model({"received": 100}, samples)
    live.add_phone(np.column_stack((t, t * 0, t * 0, -w)), 100)
    assert live.estimate(100, 101) is None
    r = live.estimate(100, 112)
    assert r["accuracy"] == pytest.approx(100)
    assert "Предварительно" in live_text(r)
    assert "без зачёта" in cycle_text({"metrics": r, "complete": False})[1]
    assert quality(t * 0, t * 0, True, 300)
    a = relative(t, w, t)
    assert quality(a, a, True, 300) is None
    with pytest.raises(ValueError):
        live.estimate(100, 114)
