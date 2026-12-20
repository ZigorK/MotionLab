import numpy as np
import pytest

from motionlab.check_planar import evaluate, sequence
from motionlab.retarget import Tracker


def test_known_static_spike():
    original = evaluate("spike", False)
    guarded = evaluate("spike", True)
    assert original["max_abs_deg"] > 10
    assert original["peak_rate_rad_s"] > 1
    assert guarded["max_abs_deg"] < 1e-8
    assert guarded["peak_rate_rad_s"] < 1e-8
    assert guarded["flagged_s"] == [1]
    assert guarded["observed"] == 59


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_fast_planar_rotation(fps):
    a = Tracker()
    b = Tracker(planar_check=True)
    for t, p, angle, damaged in sequence("fast", fps):
        q = a.update_joints(p, (640, 480), t)
        r = b.update_joints(p, (640, 480), t)
        assert not b.rejected
        assert np.isfinite(r).all()
        np.testing.assert_array_equal(q, r)
        assert b.raw[1] == pytest.approx(angle)


def test_persistent_change_and_gap():
    tracker = Tracker(planar_check=True)
    rejected = []
    for t, p, _, _ in sequence("scale"):
        q = tracker.update_joints(p, (640, 480), t)
        if tracker.rejected:
            assert tracker.rejected == [1]
            rejected.append(t)
            assert np.isfinite(q).tolist() == [True, False, False]
    assert 1 <= len(rejected) <= 7
    assert np.isfinite(q).all()
    _, old, _, _ = next(sequence("static"))
    assert np.isfinite(tracker.update_joints(old, (640, 480), 3)).all()
    assert not tracker.rejected


def test_angle_only_is_not_a_length_outlier():
    assert evaluate("angle_only", False) == evaluate("angle_only", True)


def test_lost_landmark_is_not_a_length_sample():
    tracker = Tracker(planar_check=True)
    for t, p, _, damaged in sequence("spike"):
        if damaged:
            p[16, 3] = 0
        tracker.update_joints(p, (640, 480), t)
        assert not tracker.rejected
