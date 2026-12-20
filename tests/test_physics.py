import numpy as np
from motionlab.physics import bench


def test_spring():
    e = bench()
    e.step(250)
    np.testing.assert_allclose(e.d.qpos, [0.08], atol=1e-6)


def test_force():
    e = bench("linear", force=3)
    e.step(500)
    np.testing.assert_allclose(e.d.qvel, [1.5])


def test_pendulum_period():
    e = bench("pendulum", amplitude=0.03)
    period = 2 * np.pi * np.sqrt((0.5**2 + 0.4 * 0.04**2) / (0.5 * 9.81))
    e.step(round(period * 500))
    np.testing.assert_allclose(e.d.qpos, [-0.03], atol=1e-5)


def test_no_contacts_with_reference_geometry():
    for scene in ["pendulum", "linear", "rest", "spin", "spring"]:
        e = bench(scene)
        assert e.d.ncon == 0
