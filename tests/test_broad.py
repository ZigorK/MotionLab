from motionlab.broad import evaluate
import numpy as np


def test_tilt_not_yaw():
    r = evaluate(
        np.tile([0, 0, 9.81], (100, 1)),
        np.zeros((100, 3)),
        100,
        np.tile([0.0, 0.0, 0.0, 1.0], (100, 1)),
        np.ones(100),
    )
    assert max(a["rmse_deg"] for a in r.values()) < 0.001
