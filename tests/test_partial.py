import json
from dataclasses import asdict

import numpy as np
import pytest

from motionlab.experiments import Config
from motionlab.reprocess import rerun
from motionlab.retarget import Replay, Tracker, joint_targets
from motionlab.session import encode
from motionlab.validation import tracking


def points():
    p = np.ones((33, 4))
    p[[12, 14, 16, 20], :2] = [[200, 30], [160, 70], [120, 110], [100, 130]]
    return p


@pytest.mark.parametrize(
    "missing,mask",
    [
        (12, [False, False, True]),
        (14, [False] * 3),
        (16, [True, False, False]),
        (20, [True, True, False]),
    ],
)
def test_local_dependencies(missing, mask):
    p = points()
    p[missing, 3] = 0.54
    q = Tracker().update_joints(p, (320, 240), 1)
    assert np.isfinite(q).tolist() == mask
    np.testing.assert_allclose(q[mask], np.array([-np.pi / 4, 0, 0])[mask], atol=1e-12)


def test_local_jump_and_recovery():
    tr = Tracker()
    p = points()
    tr.update_joints(p, (320, 240), 0)
    p[20, :2] = [140, 130]
    q = tr.update_joints(p, (320, 240), 0.03)
    assert np.isfinite(q).tolist() == [True, True, False]
    assert tr.last.tolist() == [0.03, 0.03, 0]
    recovered = tr.update_joints(p, (320, 240), 0.26)
    assert recovered[2] == pytest.approx(1.35)
    assert tr.last.tolist() == [0.26] * 3


def test_hold_is_not_a_measurement():
    model = Replay()
    row, _ = model.advance(0, [0.1, 0.3, 1])
    before, _ = model.advance(0.2, [0.5, 0.4, None])
    assert before["drive"][2] == 1
    assert before["target"] is before["tip_error"] is None
    assert before["joint_error"][2] is None
    # Только таймер последней оси истекает на шаге 250.
    at, _ = model.advance(0.25, None)
    after, _ = model.advance(0.26, None)
    np.testing.assert_allclose(after["drive"], [0.5, 0.4, at["actual"][2]])
    assert after["observed"] == [False] * 3
    report = tracking([row, before, after])
    assert report["tracked"] == 1
    assert [v["tracked"] for v in report["joints"].values()] == [2, 2, 1]
    assert report["joints"]["wrist"]["rmse_rad"] == pytest.approx(1)


def test_json_and_replay():
    a, b = Replay(), Replay()
    rows = []
    for i, command in enumerate(
        ([0.3, 0.1, None], [0.8, None, None], None, [1, 0.2, None])
    ):
        r, s = a.advance(i * 0.1, command)
        row = json.loads(encode(r))
        rows.append(row)
        rerun_row, samples = b.advance(row["time"], joint_targets(row))
        np.testing.assert_array_equal(rerun_row["actual"], r["actual"])
        np.testing.assert_array_equal(samples, s)
    assert tracking(rows)["joints"]["wrist"]["rmse_rad"] is None
    assert np.isnan(joint_targets({"target": None})).all()
    np.testing.assert_array_equal(joint_targets({"target": [1, 2, 3]}), [1, 2, 3])


def test_kinematic_partial():
    r = Replay(True)
    r.advance(0, [0.5, 0.3, 0.2])
    sample, imu = r.advance(0.1, [0.1, None, 0.4])
    np.testing.assert_allclose(sample["actual"], [0.1, 0.3, 0.4])
    assert not imu and sample["drive"] is None


def test_offline_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "original"
    src.mkdir()
    for name, obj in {
        "settings": {
            "config": asdict(Config()),
            "right": True,
            "kin": False,
            "preview": False,
            "lengths": [0.31, 0.26, 0.12],
        },
        "camera": {"size": [320, 240]},
        "guided": {"first_cue_monotonic": 40},
        "coefficients": None,
    }.items():
        (src / (name + ".json")).write_text(encode(obj))
    p = points()
    p[20, 3] = 0
    rows = [
        {
            "received": 40 + i / 30,
            "processed": 40.01 + i / 30,
            "time": 10 + i / 30,
            "sim_s": round(1000 * i / 30) / 1000,
            "points": p,
            "actual": [0, 0, 0],
            "target": None,
        }
        for i in range(18)
    ]
    contents = "\n".join(map(encode, rows))
    (src / "frames.jsonl").write_text(contents)
    dest, report = rerun(src)
    assert report["new_observed"] == [18, 18, 0]
    assert report["shoulder"]["new_rmse_deg"] < report["shoulder"]["old_rmse_deg"]
    assert report["new_full"] == 0
    assert (src / "frames.jsonl").read_text() == contents
    assert json.loads((dest / "guided.json").read_text())["confirmed_lifts"] == 0
    for part in ("upper", "forearm", "hand"):
        imu = np.loadtxt(dest / (part + ".csv"), delimiter=",", skiprows=1)
        assert np.isfinite(imu).all()
        assert np.ptp(imu[:, 5]) > 0.1
