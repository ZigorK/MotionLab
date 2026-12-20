import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pytest

from motionlab.drive_study import BENCHMARK, CASES, MODES
from motionlab.drive_test import CHANNELS, reference
from motionlab.replay_study import compare_recording


def test_second_protocol_complete():
    report = json.loads(BENCHMARK.read_text())
    assert not report["external"]
    assert list(report["results"]) == [case.name for case in CASES]
    for trial in CASES:
        ref, scales = reference(trial)
        group = report["results"][trial.name]
        assert list(group) == list(MODES)
        for data in group.values():
            assert list(data["channels"]) == list(CHANNELS)
            assert np.all(np.array(data["max_torque_Nm"]) <= [65, 35, 8])
            for i, key in enumerate(CHANNELS):
                m = data["channels"][key]
                if m["accuracy"] is None:
                    assert np.ptp(ref[2000:, i]) <= m["tolerance"]
                    assert m["passed"] == (m["maximum"] <= m["tolerance"])
                else:
                    n = m["rmse"] / scales[i]
                    assert m["accuracy"] == pytest.approx(max(0, 100 * (1 - n)))
                    assert m["passed"] == (n <= 0.1)


def test_comparison_cancellation_and_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("test")
    root.mkdir()
    (root / "settings.json").write_text(
        json.dumps(
            {"lengths": [0.32, 0.28, 0.1], "mounts": [[[0, 0, 0], [1, 0, 0, 0]]] * 3}
        )
    )
    f = root / "frames.jsonl"
    f.write_text(
        "".join(
            json.dumps({"time": i / 30, "joint_target": [0, i * 0.05, None]}) + "\n"
            for i in range(10)
        )
    )
    original = f.read_bytes()
    with pytest.raises(InterruptedError):
        compare_recording(root, lambda: True)
    assert not Path("runs").exists()
    dest, r, data = compare_recording(root)
    assert original == f.read_bytes()
    assert (dest / "metrics.csv").read_text().count("\n") == 13
    for m in r["results"].values():
        assert m["tip_rmse_cm"] is None
        assert m["joints"][2]["metrics"] == {}
        assert m["joints"][0]["metrics"]["accuracy"] is None
    assert np.isnan(data["target"][:, 2]).all()


def test_rehearsal_and_four_drives(tmp_path, monkeypatch):
    from motionlab.gui import W, Window

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication.instance() or W.QApplication([])
    w = Window()

    def wait():
        start = monotonic()
        while not w.start.isEnabled() and monotonic() - start < 20:
            app.processEvents()
            sleep(0.01)
        assert w.start.isEnabled(), w.statusBar().currentMessage()

    try:
        w.demo_button.click()
        wait()
        r = w.analysis.result
        assert r.report["frames"] == 180 and r.report["control"] == "smooth"
        assert not (r.root / "camera.json").exists()
        w.analysis.compare_button.click()
        wait()
        dialog = w.analysis.dialog
        assert dialog.table.rowCount() == 4
        np.testing.assert_allclose(dialog.curves["smooth"], r.frames["actual"])
        assert dialog.report["results"]["smooth"]["tip_rmse_cm"] == pytest.approx(
            r.report["tip_cm"]["rmse"]
        )
        assert dialog.report["results"]["smooth"]["joints"][1][
            "peak_force"
        ] == pytest.approx(r.report["diagnostics"]["peaks"]["forearm"]["norm"])
        dialog.joint.setCurrentIndex(2)
        assert dialog.table.item(2, 4).text() == "—"
        dialog.close()
        w.control_series.setCurrentIndex(1)
        w.control_mode.setCurrentIndex(2)
        assert w.control_mode.currentData() == "smooth"
        assert w.control_case.count() == 7
        w.control_series.setCurrentIndex(0)
        assert w.control_mode.count() == 3
    finally:
        w.close()


def test_handbook_consistency(monkeypatch):
    from dataclasses import asdict

    from motionlab.electronics import Profile
    from motionlab.gui import G, W, Window
    from motionlab.helptext import HANDBOOK, hints

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication.instance() or W.QApplication([])
    entries = hints()
    assert len(entries) > 100 and len(entries["Рука"]) == 2
    params = set(asdict(Profile())) - {"bits", "fs", "analog", "ideal", "lsm6dsox"}
    assert params <= set(entries)
    url = []
    monkeypatch.setattr(G.QDesktopServices, "openUrl", lambda u: url.append(u) or True)
    w = Window()
    try:
        w.handbook()
        assert url[0].toLocalFile() == str(HANDBOOK)
        assert "анатомическая" in w.side.toolTip()
        assert "Гц" in w.fs.toolTip() and w.demo_button.toolTip()
        assert w.analysis.compare_button.toolTip()
        app.processEvents()
    finally:
        w.close()
