import numpy as np
import pytest

from motionlab.peaks import intervals


def sample():
    f = [
        {"sim_s": k * 0.003, "received": k, "observed": [True, k != 0, True]}
        for k in range(3)
    ]
    y = np.zeros((6, 19))
    y[:, 0] = np.arange(6) / 1000
    y[2, 7] = -3
    y[3, 7:9] = [3, 4]
    y[4, 13] = -2
    return f, y


def test_peaks_boundary_and_missing_joint():
    f, y = sample()
    rows = list(intervals(f, y))
    assert len(rows) == 6
    assert rows[1]["peak_after_ms"] == 2
    assert rows[4]["peak_after_ms"] == 0
    assert rows[4]["peak_norm_m_s2"] == 5
    assert rows[4]["max_axis_m_s2"] == 4
    assert rows[4]["jump_m_s2"] == pytest.approx(np.sqrt(52))
    assert rows[4]["restored"] == "010"
    assert rows[5]["peak_after_ms"] == 1
    assert list(intervals(f, y, 1)) == rows[3:]


def test_missing_tick_fails():
    f, y = sample()
    y[3, 0] = 0.004
    with pytest.raises(ValueError):
        list(intervals(f, y))
