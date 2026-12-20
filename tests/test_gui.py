import time
import numpy as np
from motionlab.gui import Window, W


def test_controls(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication.instance() or W.QApplication([])
    w = Window()
    try:
        w.clear_cal()
        w.profile.setCurrentIndex(2)
        assert w.coeff is None
        w.duration.setValue(1)
        w.launch()
        t = time.monotonic()
        while not w.start.isEnabled() and time.monotonic() - t < 10:
            app.processEvents()
            time.sleep(0.005)
        assert w.data is not None
        assert w.table.rowCount() == 24
        assert w.renderer is not None
        np.testing.assert_allclose(w.data[1]["physics"], w.data[1]["raw"])
        w.tick()
        assert not w.model.pixmap().isNull()
        w.toggle()
        assert w.paused
        w.reset()
        assert w.data is None
    finally:
        w.close()


def test_motion_views_do_not_cover_each_other(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication.instance() or W.QApplication([])
    w = Window()
    try:
        w.show()
        w.angle.show()
        for width in [1280, 1440]:
            w.resize(width, 850)
            for live in (False, True):
                w.real.setVisible(live)
                app.processEvents()
                assert w.model.geometry().right() < w.angle.geometry().left()
                if live:
                    assert w.real.geometry().right() < w.model.geometry().left()
        w.reset()
        assert w.angle.isHidden() and w.real.isHidden()
    finally:
        w.close()
