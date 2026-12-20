import numpy as np
from motionlab.retarget import Tracker, Replay, angles, endpoints


def test_plane():
    q = angles([[0, 0], [0, 2], [3, 2], [3, 3]])
    np.testing.assert_allclose(q, [0, np.pi / 2, -np.pi / 2])
    np.testing.assert_allclose(endpoints(q, [2, 3, 1])[-1], [3, -3])


def test_rejection():
    tr = Tracker()
    p = np.ones((33, 4))
    p[[12, 14, 16, 20], :2] = [[30, 10], [30, 30], [30, 60], [30, 75]]
    np.testing.assert_allclose(tr.update(p, (100, 100), 0), 0)
    p[16, 3] = 0
    assert tr.update(p, (100, 100), 0.04) is None
    p[16] = [10, 20, 0, 1]
    assert tr.update(p, (100, 100), 0.08) is None
    assert tr.update(None, (100, 100), 0.1) is None


def test_causal():
    a = Replay()
    q = np.array([0.5, 0.4, 0.1])
    a.advance(10, None)
    r, s = a.advance(10.1, q)
    assert len(s) == 100
    np.testing.assert_allclose(r["actual"], 0, atol=1e-10)
    r, s = a.advance(10.15, None)
    assert r["tip_error"] is None and np.linalg.norm(r["actual"]) > 0
    b = Replay(True)
    r, s = b.advance(0, q)
    assert not s and r["tip_error"] < 1e-10


def test_foreshortening_warns_without_altering_target():
    t = Tracker()
    p = np.ones((33, 4))
    p[[12, 14, 16, 20], :2] = [[200, 100], [200, 250], [200, 270], [200, 300]]
    assert t.update(p, (640, 480), 0) is not None
    assert "укорочение" in t.warning
    p[16, :2] = [200, 380]
    p[20, :2] = [200, 420]
    np.testing.assert_allclose(t.update(p, (640, 480), 0.1), 0)
    assert t.warning is None


def test_missing_reason():
    t = Tracker()
    assert t.update(None, (640, 480), 0) is None
    assert t.reason and t.warning is None


def test_tracker_names_unreliable_joints():
    p = np.ones((33, 4))
    t = Tracker()
    p[16, 3] = 0.54
    p[20, 0] = 645
    assert t.update(p, (640, 480), 0) is None
    assert t.reason == "Плохо видно • запястье, кисть"
