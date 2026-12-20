import numpy as np
import pytest
from motionlab.dsp import Filter, stats, spectrum, sampling, orientation


@pytest.mark.parametrize("kind", ["mean", "fir", "butter", "cheby"])
def test_stream(kind):
    t = np.arange(1000) / 200
    x = np.sin(2 * np.pi * 60 * t)
    f = Filter(200, 20, kind=kind)
    y = np.r_[f.apply(x[:300]), f.apply(x[300:])]
    assert y[100:].std() < 0.15
    np.testing.assert_allclose(y, Filter(200, 20, kind=kind).apply(x), atol=1e-14)
    assert stats(x, 200)["frequency"] == 60
    assert spectrum(x, 200)[1].max() == pytest.approx(1.0)


def test_alias():
    assert stats(sampling(70, 100)[3], 100)["frequency"] == 30


def test_heading():
    r = list(orientation(np.tile([0, 0, 9.81, 0, 0, 1.0], (100, 1)), 100))[-1]
    assert r[0, 0] == pytest.approx(np.cos(1))
