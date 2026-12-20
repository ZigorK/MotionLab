from motionlab.camera import *
import pytest


def test_missing():
    with pytest.raises(OSError):
        AndroidUsbCameraSource("/dev/video999987")


def test_record(tmp_path):
    p = tmp_path / "test.avi"
    r = Recorder(p, 30, (160, 120))
    for i, t in enumerate([0, 1 / 30, 0.1]):
        r.add(Frame(np.full((120, 160, 3), i * 60, np.uint8), t, i, {}, t))
    r.close()
    s = VideoFileSource(p)
    assert s.read().size == (160, 120)
    assert s.read().image.mean() == pytest.approx(60, abs=2)
    assert s.read().time == 0.1 and s.drops == 1
    assert s.read() is None and not s.cap.isOpened()
