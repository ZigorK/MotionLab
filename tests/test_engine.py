from motionlab.engine import drop
import pytest


def test_free_fall():
    e = drop()
    e.step(100)
    assert e.d.time == pytest.approx(0.1)
    assert e.d.qvel[2] == pytest.approx(-0.981)
