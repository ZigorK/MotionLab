from motionlab.experiments import Config, run, reopen, export, metrics
import numpy as np
import pytest


def test_full(tmp_path):
    r = run(Config())
    out = tmp_path / "data"
    export(out, r)
    t, d, report = reopen(out)
    np.testing.assert_array_equal(d["raw"], run(Config())[1]["raw"])
    assert report["metrics"]["physics"]["ax"]["rmse"] < 0.001
    assert (
        report["metrics"]["calibrated"]["ax"]["rmse"]
        < report["metrics"]["raw"]["ax"]["rmse"]
    )
    assert len(t) == 999 and (out / "signals.png").stat().st_size > 10000


@pytest.mark.parametrize("scene", ["pendulum", "linear", "spin", "rest"])
def test_scenes(scene):
    t, d, r = run(Config(mode=scene, seconds=1))
    assert abs(d["physics"] - d["reference"]).max() < 0.01


def test_metrics():
    x = np.arange(20.0)
    assert metrics(x + 1, x, 10, 10, 0.1)["accuracy"] == 90
    assert not metrics(x, x * 0, 10, 10, 0.1)["passed"]


def test_rotated_mount_on_inclined_axis():
    c = Config(
        mode="spin",
        axis=(1.0, 2.0, -1.0),
        quat=(0.5, -0.5, 0.5, 0.5),
        pos=(0.04, 0.05, -0.03),
    )
    t, d, r = run(c)
    np.testing.assert_allclose(d["physics"], d["reference"], atol=1e-8)
