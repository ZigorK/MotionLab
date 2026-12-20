from motionlab.arm import *
from motionlab.sensors import ideal


def test_response():
    e = arm()
    e.d.ctrl[:] = [0.7, 0.45, 0.2]
    e.step(110)
    assert 0 < e.d.qpos[0] < 0.7
    assert np.linalg.norm(ideal(e, "hand")[3:]) > 0
    e.step(1600)
    np.testing.assert_allclose(e.d.qpos, e.d.ctrl, atol=0.01)
    assert e.m.nsensor == 6
