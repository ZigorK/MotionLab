import json
from pathlib import Path

import numpy as np
import pytest

from motionlab.arm import LENGTHS
from motionlab.arm_report import imu_rows, prepare
from motionlab.arm_results import analyze, delay_ms, indicators
from motionlab.electronics import Profile
from motionlab.experiments import Config
from motionlab.retarget import Tracker
from motionlab.session import motion


def exercise(profile, kin=False):
    settings = dict(
        source="exercise",
        preview=False,
        kin=kin,
        lengths=LENGTHS,
        right=True,
        config=Config(seconds=0.35, profile=profile),
        exercise="curl",
        coeff=None,
    )
    return Path(
        motion(settings, lambda _: None, lambda: False, lambda: False, lambda: False)
    )


@pytest.mark.parametrize(
    "profile",
    [
        Profile(),
        Profile(analog=True),
        Profile(ideal=True),
        Profile(fs=208, lsm6dsox=True),
    ],
)
def test_sensor_report(tmp_path, monkeypatch, profile):
    monkeypatch.chdir(tmp_path)
    root = exercise(profile)
    result = prepare(root)
    report = json.loads((root / "arm_report.json").read_text())
    assert report["warnings"] == [] and not report["retrospective"]
    assert len(list(imu_rows(report))) == 54
    assert "Внешняя валидация не выполнена" in (root / "arm_report.html").read_text()
    for part, signals in result.signals.items():
        assert ("code" in signals) == (not profile.ideal)
        assert ("voltage" in signals) == profile.analog
        if profile.analog:
            volts = signals["code"] * profile.vref / (2**profile.bits - 1)
            assert np.allclose(
                volts[:, 0],
                signals["raw"][:, 0] * profile.volts_per_unit[0] + profile.zero,
            )
            assert (
                np.abs(signals["quant_V"]).max()
                <= profile.vref / (2**profile.bits - 1) / 2 + 1e-12
            )
        if profile.ideal:
            np.testing.assert_allclose(signals["reference"], signals["raw"], atol=1e-8)
        m = report["imu"][part]["metrics"]["raw"]["ax"]
        err = signals["raw"][:, 0] - signals["reference"][:, 0]
        assert m["rmse"] == pytest.approx(np.sqrt(np.mean(err**2)))
        assert m["mae"] == pytest.approx(np.mean(abs(err)))
    if not profile.ideal:
        assert report["clipping"]["samples"] > 0
        (root / "hand_adc.csv").unlink()
        assert "code" not in analyze(root).signals["hand"]


def test_partial_and_no_reference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = exercise(Profile())
    f = root / "frames.jsonl"
    rows = list(map(json.loads, f.read_text().splitlines()))
    rows[0]["joint_target"][1] = None
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "ideal.csv").unlink()
    result = prepare(root)
    assert result.report["tip_frames"] == len(rows) - 1
    assert result.report["joints"][1]["coverage"] == pytest.approx(
        100 * (len(rows) - 1) / len(rows)
    )
    assert np.isnan(result.frames["error"][0, 1])
    assert not list(imu_rows(result.report))
    assert result.report["warnings"]
    k = prepare(exercise(Profile(), True))
    assert not k.signals and k.report["joints"][1]["metrics"]["accuracy"] is None


def test_protocol_and_lag():
    assert indicators(np.ones(6), np.zeros(6), 90, 1)["accuracy"] is None
    m = indicators(np.full(6, 9.0), np.arange(6), 90, 1)
    assert m["accuracy"] == 90 and m["passed"]
    t = np.arange(500) / 50
    q = np.sin(t * 5 + 0.9 * t * t)
    assert delay_ms(t, q, np.roll(q, 3)) == pytest.approx(60)
    q[2] = np.nan
    assert delay_ms(t, q, np.roll(q, 3)) is None


def test_elbow_branch_is_not_opposite_stop():
    tracker = Tracker()
    for i, x in enumerate((158, 162)):
        p = np.ones((33, 4))
        p[[12, 14, 16, 20], :2] = [[160, 30], [160, 130], [x, 40], [x, 15]]
        q = tracker.update_joints(p, (320, 240), i / 30)
        assert np.isnan(q[1]) and "пределом" in tracker.warning
