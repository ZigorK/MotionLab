from motionlab.electronics import Profile, adc, dac, measure, registers
import numpy as np
import pytest


def test_adc():
    c, v = adc(np.array([-1, 1, 1.9, 4]), 2, 3.0)
    assert list(c) == [0, 1, 2, 3]
    assert list(v) == list(c)
    z, f = dac(c, 2, 3.0, 100, 20)
    assert z[20] == 1 and 0 < f[20] < 1


def test_mem():
    r = registers([-2, 257])
    assert list(r.values()) == [254, 255, 1, 1]


@pytest.mark.parametrize("analog", [True, False])
def test_acquisition(analog):
    p = Profile(analog=analog, delay_ms=0)
    run = lambda: measure(np.full((1000, 6), 1000.0), p, np.random.default_rng(42))
    a = run()
    assert a["raw"].shape == (200, 6)
    assert np.array_equal(a["raw"], run()["raw"])
    if analog:
        assert abs(a["quant_V"]).max() <= 3.3 / 65535 / 2
    else:
        assert a["code"].min() == 32767


def test_seed():
    run = lambda: measure(np.zeros((1000, 6)), Profile(), np.random.default_rng(22))
    assert np.array_equal(run()["code"], run()["code"])
    assert run()["index"][0] == 5


@pytest.mark.parametrize("analog", [True, False])
def test_blocks(analog):
    from motionlab.electronics import Stream

    x = np.random.default_rng(998).normal(size=(101, 6))
    p = Profile(analog=analog, delay_ms=13)
    a = Stream(p, 21)
    b = Stream(p, 21)
    expected = a.apply(x)
    pieces = [b.apply(z) for z in np.split(x, [4, 7, 23, 48])]
    np.testing.assert_array_equal(
        expected["raw"], np.vstack([v["raw"] for v in pieces])
    )
