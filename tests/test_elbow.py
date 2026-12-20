import json

import numpy as np
import pytest

from motionlab.elbow import analyze, integrate


def test_common_rotation_and_sign():
    t = np.arange(21) / 10
    at = np.array([0.15, 0.85, 1.55])
    w = np.sin(t)
    np.testing.assert_allclose(integrate(t, w, w, at), 0)
    np.testing.assert_allclose(integrate(t, w, w + 2, at), -2 * (at - at[0]))
    np.testing.assert_allclose(integrate(t, t, np.zeros_like(t), t), t**2 / 2)


@pytest.mark.parametrize("at", [[0, 3], [0, 0], [1, 0.5], [1, np.nan]])
def test_clock(at):
    with pytest.raises(ValueError):
        integrate([0, 1], [1, 1], [0, 0], at)


def test_reconstruction(tmp_path):
    settings = {"kin": False, "mounts": None, "config": {"profile": {"fs": 10}}}
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    (tmp_path / "guided.json").write_text('{"first_cue_monotonic": 50}')
    frames = [
        {"received": 50 + t, "sim_s": t, "actual": [0, 1.1 - t, 0]}
        for t in (0, 0.5, 1, 1.5)
    ]
    (tmp_path / "frames.jsonl").write_text("\n".join(map(json.dumps, frames)))

    def samples(segment, n):
        t = np.arange(n) / 10
        w = 1.0 if segment == "forearm" else 0.0
        np.savetxt(
            tmp_path / (segment + ".csv"),
            np.column_stack([t, *[t * 0 + w * k for k in (1.1, 1, 1)]]),
            delimiter=",",
            header="time_s,raw_wy,calibrated_wy,filtered_wy",
            comments="",
        )

    samples("upper", 11)
    samples("forearm", 11)
    r = analyze(tmp_path)
    assert r["compared"] == 3 and r["frames"] == 4
    assert r["raw"]["end_error_deg"] == pytest.approx(np.degrees(-0.1))
    assert r["calibrated"]["max_abs_deg"] < 1e-10
    samples("forearm", 10)
    with pytest.raises(ValueError, match="IMU"):
        analyze(tmp_path)
