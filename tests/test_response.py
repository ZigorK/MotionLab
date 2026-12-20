import numpy as np
import pytest

from motionlab.response import harmonic, response


def test_known_phase_and_bias():
    t = np.arange(341) / 253
    omega = 2 * np.pi * 1.7
    z = harmonic(t, 4 + 0.7 * np.sin(omega * (t - 0.073)), 1.7)
    assert abs(z) == pytest.approx(0.7)
    assert -np.angle(z) / omega == pytest.approx(0.073)
    with pytest.raises(ValueError):
        harmonic(t, np.zeros_like(t), 1.7)


def test_discrete_filter_and_hold_against_analytic_transfer():
    # 25 Гц дают ровно 40 шагов на кадр и исключают округление времени.
    hz = 2
    r, trace = response(hz, 25)
    pole = np.exp(-1 / (25 * 0.035))
    omega = 2 * np.pi * hz
    lowpass = (1 - pole) / (1 - pole * np.exp(-1j * omega / 25))
    assert r["filter_gain"] == pytest.approx(abs(lowpass), abs=1e-10)
    assert r["filter_ms"] == pytest.approx(-1000 * np.angle(lowpass) / omega)
    assert r["hold_ms"] == pytest.approx(19.5)
    assert r["hold_gain"] == pytest.approx(np.sinc(hz / 25) / np.sinc(hz / 1000))
    assert r["total_ms"] == pytest.approx(
        sum(r[k] for k in ("filter_ms", "hold_ms", "dynamics_ms"))
    )
    assert r["gain"] == pytest.approx(
        np.prod([r[k] for k in ("filter_gain", "hold_gain", "dynamics_gain")])
    )
    assert 0 < r["dynamics_ms"] < 120
    assert trace[40, 3] == pytest.approx(0, abs=1e-10)
    assert trace[40, 2] > 0
    assert trace[41, 3] > 0


def test_real_frame_grid_rmse_no_shift():
    r, data = response(0.5, 30)
    t, ref, held, actual = data.T
    np.testing.assert_allclose(ref, np.sin(np.pi * t))
    # Округление каждого кадра отдельно, а не 33 мс с накоплением ошибки.
    np.testing.assert_array_equal(np.flatnonzero(np.diff(held))[:3] + 1, [33, 67, 100])
    expected = np.degrees(np.sqrt(np.mean((actual[t >= 2] - ref[t >= 2]) ** 2)))
    assert r["rmse_deg"] == pytest.approx(expected)
