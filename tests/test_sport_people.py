import numpy as np
import pytest

from motionlab.sport.people import Athlete, Tracker


def figure(x):
    p = np.ones((33, 4))
    p[:, 0] = x
    p[23:25, 1] = 101
    return p


def test_id_order_overlap_and_loss():
    tr = Tracker(2, True)
    a, b = figure(0), figure(150)
    assert tr.update(0, [a, b])[0] is b
    assert tr.update(0.04, [b, a])[0] is b
    assert tr.update(0.08, [a, figure(20)]) == [None, None]
    assert tr.update(0.1, [b]) == [None, None]
    assert tr.update(0.18, [a, b])[0] is b
    assert tr.update(1, [a, b]) == [None, None] and tr.locked
    assert Tracker(1).update(0, [a, b]) == [None]


def test_profile():
    athlete = Athlete(upper=30, forearm=25, arm=74, palm=19)
    assert athlete.arm_ratio() == pytest.approx(30 / 55)
    assert athlete.side("jab") == 0
    assert Athlete.load(athlete.data()).side("cross") == 1
    athlete.arm = 40
    with pytest.raises(ValueError):
        athlete.data()
