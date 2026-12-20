import time
from pathlib import Path

import numpy as np

from motionlab.gui import W, Window


def test_stop_report_reopen_and_switch_to_bench(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication.instance() or W.QApplication([])
    w = Window()

    def wait(done):
        start = time.monotonic()
        while not done() and time.monotonic() - start < 12:
            app.processEvents()
            time.sleep(0.005)
        assert done(), w.statusBar().currentMessage()

    try:
        w.show()
        w.scene.setCurrentIndex(5)
        w.profile.setCurrentIndex(1)
        w.duration.setValue(6)
        w.launch()
        wait(lambda: len(w.targets) > 9)
        w.stop()
        wait(w.start.isEnabled)
        ui = w.analysis
        assert w.tabs.currentWidget() is ui.page
        root = Path(w.last_root)
        assert (root / "arm_report.html").exists()
        assert w.table.rowCount() == 54 and ui.joints.rowCount() == 3
        assert w.drives.currentIndex() == 0 and w.drives.count() == 2
        assert len(ui.command.listDataItems()) == 3
        assert len(ui.torque.listDataItems()) == 1
        assert len(w.wave.listDataItems()) == len(w.spec.listDataItems()) == 4
        assert len(w.err.listDataItems()) == 3
        assert all(g.listDataItems() for g in (w.volt, w.quant, w.elec))
        ui.segment.setCurrentIndex(1)
        w.axis.setCurrentIndex(4)
        y = w.wave.listDataItems()[1].getData()[1]
        assert np.allclose(
            y, np.loadtxt(root / "forearm.csv", delimiter=",", skiprows=1)[:, 5]
        )
        ui.joint.setCurrentIndex(1)
        ui.show_tip.setChecked(True)
        assert np.allclose(
            ui.difference.listDataItems()[0].getData()[1], ui.result.frames["tip"]
        )
        ui.cursor.setValue(2)
        assert "Кадр 2" in ui.values.text()
        ui.pick_imu(0, 0)
        assert w.axis.currentIndex() == ui.segment.currentIndex() == 0
        assert w.tabs.currentWidget() is w.wave
        dest = tmp_path / "export.html"
        monkeypatch.setattr(
            W.QFileDialog, "getSaveFileName", lambda *a: (str(dest), "")
        )
        w.save()
        assert dest.read_bytes() == (root / "arm_report.html").read_bytes()
        assert dest.read_text().count("<details>") == 18
        w.reset()
        assert not ui.result and not w.err.listDataItems()
        monkeypatch.setattr(W.QFileDialog, "getExistingDirectory", lambda *a: str(root))
        w.open()
        wait(w.start.isEnabled)
        assert ui.result.root == root and w.tabs.currentWidget() is ui.page
        assert ui.events.rowCount() > 0
        ui.focus_event(0, 0)
        w.scene.setCurrentIndex(0)
        w.duration.setValue(1)
        w.launch()
        wait(w.start.isEnabled)
        assert w.data is not None and ui.result is None
        assert w.table.rowCount() == 24
    finally:
        w.close()


def test_archive_modes_and_switching(tmp_path, monkeypatch):
    import json

    from motionlab.arm import LENGTHS
    from motionlab.arm_report import prepare
    from motionlab.experiments import Config
    from motionlab.session import motion

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication.instance() or W.QApplication([])
    w = Window()
    w.show()
    try:
        for kin in (False, True):
            o = dict(
                source="exercise",
                preview=False,
                kin=kin,
                lengths=LENGTHS,
                right=True,
                config=Config(seconds=0.25),
                exercise="curl",
                coeff=None,
            )
            root = Path(
                motion(o, lambda _: None, lambda: False, lambda: False, lambda: False)
            )
            data = json.loads((root / "settings.json").read_text())
            del data["analysis_protocol"]
            (root / "settings.json").write_text(json.dumps(data))
            result = prepare(root)
            assert result.report["retrospective"]
            w.show_arm(result)
            app.processEvents()
            assert not w.volt.listDataItems() and not w.quant.listDataItems()
            assert len(w.elec.listDataItems()) == int(not kin)
            assert len(w.spec.listDataItems()) == (0 if kin else 4)
            assert w.table.rowCount() == (0 if kin else 54)
            assert "Внешняя валидация не выполнена" in w.analysis.external.text()
            if not kin:
                (root / "hand_adc.csv").unlink()
                w.show_arm(prepare(root))
                assert not w.elec.listDataItems()
                assert "не записаны" in w.elec.plotItem.titleLabel.text
    finally:
        w.close()
