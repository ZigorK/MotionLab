from motionlab.sensors import ideal, record
from motionlab.physics import bench, Mount
import numpy as np


def test_static():
    e = bench(
        "rest", mounts=[Mount(), Mount("side", quat=(0.70710678, 0, 0.70710678, 0))]
    )
    np.testing.assert_allclose(ideal(e), [0, 0, 9.81, 0, 0, 0], atol=1e-10)
    np.testing.assert_allclose(ideal(e, "side"), [-9.81, 0, 0, 0, 0, 0], atol=1e-10)


def test_rotation():
    e = bench("spin", speed=2, mounts=[Mount(pos=(0.15, 0, 0))])
    e.step(400)
    np.testing.assert_allclose(ideal(e), [-0.6, 0, 9.81, 0, 0, 2], atol=1e-9)


def test_tangent():
    e = bench("spin", mounts=[Mount(pos=(0.15, 0, 0))])
    e.d.qfrc_applied[0] = 0.1
    e.forward()
    np.testing.assert_allclose(ideal(e)[1], 0.15 * 0.1 / (0.14**2 / 6))


def test_linear():
    t, y = record(bench("linear", force=2), 0.1)
    np.testing.assert_allclose(t, np.arange(100) * 0.001)
    np.testing.assert_allclose(y[:, 0], 2)
