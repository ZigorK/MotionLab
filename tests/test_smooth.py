import numpy as np
import pytest

from motionlab.arm_reference import elbow, images
from motionlab.drive_test import compare, reference, simulate
from motionlab.retarget import Replay


@pytest.mark.parametrize("angle", [30, 90, 145])
def test_smooth_stop_and_settling(angle):
    r = Replay(control="smooth")
    rows = []

    def record(i, d, x):
        rows.append(np.r_[d.qpos, d.qvel, d.actuator_force, r.motor.out])

    r.trace = record
    for i in range(91):
        q = np.deg2rad(angle) if 9 <= i < 45 else 0
        r.advance(i / 30, [0, q, 0])
    a = np.array(rows)
    assert a[:, 1].max() <= np.deg2rad(angle + 1)
    assert a[1400, 1] == pytest.approx(np.deg2rad(angle), abs=0.001)
    assert abs(a[-250:, :6]).max() < 0.0001
    assert np.all(abs(a[:, 6:9]) <= [65, 35, 8])
    assert abs(a[:, 9:]).max() <= 140
    assert abs(np.diff(a[:, 9:], axis=0)).max() <= 6.5 + 1e-10


def test_smooth_loss_reacquisition_no_future():
    a, b = Replay(control="smooth"), Replay(control="smooth")
    for i in range(6):
        for r in (a, b):
            r.advance(i / 30, [0, i * 0.05, 0])
    first, xa = a.advance(0.21, [0, 0, 0])
    second, xb = b.advance(0.21, None)
    np.testing.assert_array_equal(xa, xb)
    np.testing.assert_array_equal(first["actual"], second["actual"])
    assert second["target"] is None
    hold, _ = b.advance(0.35, None)
    end, _ = b.advance(0.65, None)
    np.testing.assert_allclose(hold["drive"], end["drive"])
    b.advance(0.7, [0, -0.8, 0])
    assert b.motor.v[1] == b.motor.acc[1] == 0
    assert len(b.motor.history[1]) == 1
    b.advance(0.73, [0, 0.8, 0])
    assert len(b.motor.history[1]) == 1


def test_development_slow_motion():
    case = elbow(0.5, 1.0)
    ref, scales = reference(case)
    y, tau, details = simulate(images(case), "smooth")
    m = compare(case, y, ref, scales)
    assert details["accepted"] == [180] * 3
    assert np.max(abs(tau)) > 1
    assert all(
        m[key]["passed"] for key in ("elbow", "forearm_wy", "forearm_ax", "hand_ax")
    )
    assert m["hand_ax"]["all_rmse"] > m["hand_ax"]["rmse"]
