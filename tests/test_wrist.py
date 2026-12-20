import numpy as np
import pytest

from motionlab.wrist import compare, directions


@pytest.mark.parametrize("right", [True, False])
def test_visibility(right):
    p = np.ones((33, 4))
    ids = np.array([14, 16, 20, 18, 22]) - (0 if right else 1)
    p[ids, :2] = [[30, 5], [30, 40], [50, 40], [29, 41], [30, 60]]
    p[ids[2], 3] = 0.1
    result = directions(p, (80, 80), right)
    np.testing.assert_allclose(result, [np.nan, np.nan, 0])
    p[ids[0], 0] = -1
    assert np.isnan(directions(p, (80, 80), right)).all()


def test_training_does_not_use_test_data():
    t = np.arange(32)
    a = np.radians(np.full(32, -178.0))
    b = np.radians(np.full(32, 178.0))
    a[17] = np.nan
    b[16:] += np.radians(30)
    r, e = compare(t, a, b)
    assert r["offset_deg"] == pytest.approx(4)
    assert r["mae_deg"] == pytest.approx(30)
    assert r["test_frames"] == 15 and r["extra_frames"] == 1
    assert np.isnan(e[:16]).all() and np.isnan(e[17])


def test_insufficient_overlap():
    r, e = compare(np.arange(32), np.full(32, np.nan), np.zeros(32))
    assert r["mae_deg"] is None and np.isnan(e).all()
