from motionlab.virtual import *


def test_marker_motion():
    s = SimulationCameraSource(target(), fps=10)
    try:
        for i in range(6):
            f = s.read()
            m = markers(f.image, s.k)
            assert set(m) == {3, 9}
            a = 0.8 * i / 10
            np.testing.assert_allclose(
                m[9][2], [0.105 * np.cos(a), -0.105 * np.sin(a), 0.7], atol=0.015
            )
            assert relative(m[3], m[9]) < 0.2
            assert abs(np.arctan2(-m[3][1][1, 0], m[3][1][0, 0]) - a) < 0.03
    finally:
        s.close()


def test_virtual_board():
    from motionlab.vision import corners

    s = SimulationCameraSource(target(True), pos=(0, 0, 0.45))
    try:
        assert corners(s.read().image).shape[0] == 54
    finally:
        s.close()
