import numpy as np
import pytest
from motionlab.calibration import (
    calibrate,
    correct,
    save,
    load,
    static,
    series,
    bench,
    fit,
)
from motionlab.electronics import Profile


def test_independent(tmp_path):
    p = Profile()
    rng = np.random.default_rng(4)
    c = calibrate(p, rng)
    path = tmp_path / "c.json"
    save(path, c)
    axis = np.array([2.0, -1.0, 2.0]) / 3
    for e, sl, target in [
        (static(axis), slice(3), axis * 9.81),
        (bench("spin", axis=axis, speed=1.3), slice(3, None), axis * 1.3),
    ]:
        raw = series(e, p, rng)
        y = correct(raw, load(path))
        assert np.linalg.norm(y[:, sl].mean(0) - target) < 0.01
        assert np.linalg.norm(y[:, sl] - target) < np.linalg.norm(raw[:, sl] - target)
        assert np.std(y[:, sl], axis=0).min() > 0


def test_degenerate():
    with pytest.raises(ValueError):
        fit(np.zeros((6, 3)), np.zeros((6, 3)))


def test_check_report():
    from motionlab.calibration import verify

    p = Profile()
    coeff = calibrate(p, np.random.default_rng(42))
    check = verify(p, coeff, 42)
    for k in ("acc", "gyro"):
        assert max(check[k]["after"]["rmse"]) < max(check[k]["before"]["rmse"])
