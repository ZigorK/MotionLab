import numpy as np
import pytest

from motionlab.sport.catalog import CATALOG, builtin, choices, required


def test_measured_samples():
    for ex, profile in CATALOG.items():
        assert sum(f[3] for f in profile.features) == pytest.approx(1)
        for n in profile.counts:
            for key, _ in choices(ex, n):
                t, p, a, m = builtin(ex, n, key)
                assert p.shape == (len(t), n, 33, 4)
                if ex in ("pushup", "pullup"):
                    assert m["source"].startswith("https://www.dvidshub.net/video/")
                    assert np.allclose(np.diff(t), 1 / m["rate"])
                    assert p[:, :, required(ex, a[0]), 3].min() >= 0.5
                    assert np.ptp(p[:, 0, 11, 1]) > 75
                    continue
                assert m["source"].startswith("https://mocap.cs.cmu.edu/")
                assert np.allclose(np.diff(t), 1 / 120)
                assert p[:, :, required(ex, a[0]), 3].min() == 1
                assert np.ptp(p[:, 0, 15 + a[0].side(ex), :2], axis=0).max() > 250
    with pytest.raises(ValueError):
        builtin("jab", 2)
