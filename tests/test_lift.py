from motionlab.lift import evaluate_cycle
import numpy as np
import pytest


def sample(t, arm, elbow=0):
    p = np.ones((33, 4))
    a, b = np.radians([arm, arm + elbow])
    p[12, :2] = [300, 150]
    p[14, :2] = p[12, :2] + 100 * np.array([-np.sin(a), np.cos(a)])
    p[16, :2] = p[14, :2] + 80 * np.array([-np.sin(b), np.cos(b)])
    return dict(points=p.tolist(), received=10 + t, target=[0, 0, 0])


def cycle(peak=90, flex=0):
    return [sample(t, peak if 3 <= t < 4 else 0, flex) for t in np.arange(240) / 30]


def test_correct_lift():
    d = evaluate_cycle(cycle(), 10)
    assert d["status"] == "confirmed"
    assert d["phases"]["raised"]["straight_pose_s"] == pytest.approx(29 / 30)


@pytest.mark.parametrize("angle,bend", [(0, 0), (90, 70), (-90, 0), (40, 0)])
def test_wrong_movement(angle, bend):
    d = evaluate_cycle(cycle(angle, bend), 10)
    assert d["status"] == "unconfirmed"


def test_no_bridge():
    rows = cycle()
    for i in [98, 106, 114]:
        rows[i]["target"] = None
    assert evaluate_cycle(rows, 10)["status"] == "unconfirmed"
    assert evaluate_cycle(rows[:60] + rows[150:], 10)["status"] == "insufficient"
    assert evaluate_cycle([], 10)["status"] == "insufficient"


def test_ambiguous():
    rows = cycle()
    for v in rows[90:120]:
        v["projection_warning"] = "укорочение"
    d = evaluate_cycle(rows, 10)
    assert d["status"] == "insufficient" and d["tracked"] == 240
    assert d["phases"]["raised"]["straight_pose_s"] == 0


def test_pose_check_requires_hold_and_return():
    from motionlab.lift import PoseCheck

    probe = PoseCheck()
    for i in range(10):
        probe.observe(sample(i / 30, 90))
    probe.observe({**sample(10 / 30, 90), "target": None, "missing_reason": "кисть"})
    assert probe.feedback == "кисть"
    for i in range(11, 21):
        probe.observe(sample(i / 30, 90))
    assert not probe.raised
    for i in range(21, 27):
        probe.observe(sample(i / 30, 90))
    assert probe.raised and not probe.ready
    for i in range(27, 40):
        probe.observe(sample(i / 30, 10))
    assert probe.ready


def test_pose_check_rejects_problematic_poses():
    from motionlab.lift import PoseCheck

    probe = PoseCheck()
    for i in range(30):
        probe.observe(sample(i / 30, 90, 50))
    for i in range(30, 60):
        probe.observe({**sample(i / 30, 90), "projection_warning": "геометрия"})
    assert not probe.raised


def test_segment_visibility():
    from motionlab.visibility import observed, measure

    size = (640, 480)
    r = sample(0, 90)
    r["target"] = None
    r["points"][20][3] = 0.1
    assert observed(r, size) == pytest.approx((90, 0), abs=1e-8)
    report, _ = measure([r], 10, size)
    assert report["overall"]["through_wrist"] == 1
    assert report["overall"]["complete_target"] == 0
    assert report["windows"][1]["peak_deg"] is None
    r["points"][16][3] = 0.54
    shoulder, elbow = observed(r, size)
    assert shoulder == 90 and np.isnan(elbow)
    r["points"][14][0] = -1
    assert np.isnan(observed(r, size)).all()
    assert np.isnan(observed({"points": None}, size)).all()


def test_visibility_gap_and_low_confidence():
    from motionlab.visibility import measure

    rows = [sample(i / 30, 90) for i in range(30)]
    rows[15]["points"][16][3] = 0.1
    report, _ = measure(rows, 10, (640, 480))
    assert report["overall"]["high_s"] == pytest.approx(29 / 30)
    assert report["overall"]["high_straight_s"] == pytest.approx(14 / 30)
    with pytest.raises(ValueError):
        measure(rows[::-1], 10, (640, 480))
