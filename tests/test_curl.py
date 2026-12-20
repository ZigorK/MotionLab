import json

import numpy as np
import pytest

from motionlab.curl import analyze, repetitions


def count(values):
    return repetitions(np.arange(len(values)) / 20, values)


def test_multiple_and_timing():
    low, high = [10] * 8, [120] * 8
    events = count(low + high + low + high + low)
    assert len(events) == 2
    assert events[0]["bent_s"] == pytest.approx(0.4)
    assert events[0]["return_s"] == pytest.approx(0.8)


@pytest.mark.parametrize(
    "angles",
    [
        [100] * 10 + [0] * 10,
        [0] * 10 + [100] * 10,
        [0] * 10 + [105] * 4 + [0] * 10,
        [0] * 10 + [100] * 10 + [np.nan] + [0] * 10,
        [10] * 10 + [60] * 10 + [10] * 10,
    ],
)
def test_incomplete(angles):
    assert not count(angles)


def test_clock():
    t = np.arange(30) / 20
    t[18:] += 0.4
    assert not repetitions(t, [0] * 10 + [150] * 10 + [0] * 10)
    with pytest.raises(ValueError):
        repetitions(t[::-1], np.zeros(30))


def test_saved_session(tmp_path):
    source = '{"first_cue_monotonic": 45}'
    (tmp_path / "guided.json").write_text(source)
    (tmp_path / "settings.json").write_text('{"right":true}')
    frames = []
    for i, angle in enumerate([0] * 10 + [160] * 10 + [0] * 10):
        p = np.ones((33, 4))
        p[12, :2] = [200, 100]
        p[14, :2] = [200, 200]
        p[16, :2] = p[14, :2] + 80 * np.array(
            [-np.sin(np.radians(angle)), np.cos(np.radians(angle))]
        )
        q = [0, -min(2.65, float(np.radians(angle))), 0]
        frames.append(
            {"received": 45 + i / 20, "points": p.tolist(), "target": q, "actual": q}
        )
    frames.append({"received": 77})
    (tmp_path / "frames.jsonl").write_text("\n".join(map(json.dumps, frames)))
    r = analyze(tmp_path)
    assert r["repetitions"][0]["peak_deg"] == pytest.approx(160)
    assert r["at_command_limit"] == r["over_limit"] == 10
    assert r["rmse_signed_tracking_deg"] == 0
    assert r["rmse_projection_to_model_deg"] == pytest.approx(
        (160 - np.degrees(2.65)) / np.sqrt(3)
    )
    assert json.loads((tmp_path / "curl.json").read_text()) == r
    assert (tmp_path / "guided.json").read_text() == source
    assert np.loadtxt(tmp_path / "curl.csv", delimiter=",", skiprows=1).shape == (30, 5)
    assert (tmp_path / "curl.png").read_bytes().startswith(b"\x89PNG")


def test_curl_prompts():
    from motionlab.guided import cue

    for start in range(7, 39, 8):
        assert "Согни правый локоть" in cue(start, "curl")
        assert "Держи" in cue(start + 3, "curl")
        assert "Разогни" in cue(start + 4, "curl")
        assert "внизу" in cue(start + 7, "curl")
        assert "прямую руку" in cue(start, "lift")


def test_guided_curl_no_target(tmp_path):
    from motionlab.guided import analyze

    frames = [
        {
            "received": t,
            "processed": t + 0.01,
            "target": None,
            "actual": [0] * 3,
            "tip_error": None,
        }
        for t in (11, 11.05, 11.1)
    ]
    (tmp_path / "frames.jsonl").write_text("\n".join(map(json.dumps, frames)))
    r = analyze(tmp_path, 11, "curl")
    assert r["curl_count"] == 0 and "confirmed_lifts" not in r
    assert r["test"]["tracked"] == 0
    assert (
        json.loads((tmp_path / "curl.json").read_text())["rmse_signed_tracking_deg"]
        is None
    )
