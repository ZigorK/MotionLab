import numpy as np
import pytest

from motionlab.arm_reference import Trial, analytic, elbow, images
from motionlab.control import offline_plan
from motionlab.drive_test import T, compare, reference, simulate
from motionlab.retarget import Replay
from motionlab.session import motion


def test_elbow_reference_local_signs_and_levers():
    # Нулевой угол в t=0, максимальная скорость. В t=1/4 с ситуация обратная.
    r = analytic(elbow(1.0, 1.0), [0, 0.25])
    w = 2 * np.pi
    np.testing.assert_allclose(r[:, 3:9], np.tile([0, 0, 9.81, 0, 0, 0], (2, 1)))
    for i, lever in [(9, 0.26 * 0.8), (15, 0.26 + 0.12 * 0.8)]:
        np.testing.assert_allclose(
            r[0, i : i + 6], [0, 0, 9.81 + lever * w * w, 0, -w, 0], atol=1e-10
        )
        np.testing.assert_allclose(
            r[1, i : i + 6],
            [-lever * w * w + 9.81 * np.sin(1), 0, 9.81 * np.cos(1), 0, 0, 0],
            atol=1e-10,
        )


def test_combined_analytic_against_numerical_world_derivative():
    task = Trial("test", (0.2, 0.3, 0.1), (1.0, 1.5, 2.0))
    t = 0.135
    h = 1e-4

    def position(time):
        a, b, c = np.array([0.2, 0.3, 0.1]) * np.sin(
            2 * np.pi * time * np.array([1.0, 1.5, 2.0])
        )
        return (
            -0.31j * np.exp(1j * a)
            - 0.26j * np.exp(1j * (a + b))
            - 0.096j * np.exp(1j * (a + b + c))
        )

    a = (position(t + h) - 2 * position(t) + position(t - h)) / h**2
    q = analytic(task, [t])[0]
    f = (a + 9.81j) * np.exp(-1j * sum(q[:3]))
    np.testing.assert_allclose(q[[15, 17]], [f.real, f.imag], atol=1.0e-5)


def test_no_bridge_or_leak_across_missing_points():
    t = np.arange(61) / 30
    q = np.column_stack([t * 0.1, t * 0.2, t * 0.3])
    q[25:31, 1] = np.nan
    one = offline_plan(t, q)
    q[31:, 1] = 1.0
    two = offline_plan(t, q)
    np.testing.assert_allclose(one[:801], two[:801])
    assert np.isnan(one[801:1033, :, 1]).all()
    assert np.isfinite(one[:, :, 0]).all()
    assert one[450, 1, 1] == pytest.approx(0.2, abs=1.0e-3)


def test_live_does_not_consume_offline_plan():
    with pytest.raises(ValueError):
        Replay(control="predict", plan=np.zeros((4, 3, 3)))
    with pytest.raises(ValueError):
        Replay(control="offline")
    with pytest.raises(ValueError):
        motion({"control": "offline", "source": "/dev/video0"}, None, None, None, None)


def test_predict_short_horizon_and_timestamps():
    a = Replay(control="predict")
    a.advance(1.0, [0, 0, 0])
    r, s = a.advance(1.05, [0, 0.2, 0])
    np.testing.assert_allclose(r["actual"], 0, atol=1e-10)
    r, s = a.advance(1.06, None)
    assert r["drive"][1] == pytest.approx(0.24)
    assert not any(r["observed"]) and r["target"] is None
    r, s = a.advance(1.15, None)
    assert r["drive"][1] == pytest.approx(0.36)
    assert s[0][0] == pytest.approx(0.06)


@pytest.mark.parametrize("mode", ["position", "predict", "offline"])
def test_step_return_under_limits(mode):
    t = np.arange(121) / 30
    cmd = np.zeros((len(t), 3))
    cmd[9:60] = [1, 0.9, 0.4]
    plan = offline_plan(t, cmd) if mode == "offline" else None
    rows = []

    def record(i, d, x):
        rows.append(np.r_[d.qpos, d.qvel, d.actuator_force])

    r = Replay(control=mode, plan=plan, trace=record)
    for stamp, target in zip(t, cmd, strict=True):
        r.advance(stamp, target)
    v = np.array(rows)
    assert v.shape == (4000, 9)
    assert np.isfinite(v).all()
    assert np.all(abs(v[:, 6:]) <= [65, 35, 8])
    np.testing.assert_allclose(v[1600, :3], cmd[48], atol=0.001)
    assert abs(v[-500:, :6]).max() < 1.0e-4


def test_acceleration_at_command_boundary():
    r = Replay()
    r.advance(0, [0, 0.2, 0])
    expected = r.e.d.sensor("forearm_accelerometer").data.copy()
    _, s = r.advance(0.002, None)
    np.testing.assert_allclose(s[0][7:10], expected)
    assert abs(expected[0]) > 1.0


def test_score_applies_exact_threshold_and_stationary_exceptions():
    case = elbow(1.0, 1.0)
    ref, scale = reference(case)
    y = ref.copy()
    y[:, 1] += 0.101
    y[3000, 0] = np.deg2rad(1.01)
    y[1000, 1] = 2.0
    r = compare(case, y, ref, scale)
    assert r["elbow"]["accuracy"] == pytest.approx(89.9)
    assert not r["elbow"]["passed"] and r["elbow"]["all_peak_error"] > 1.0
    assert r["shoulder"]["accuracy"] is None and not r["shoulder"]["passed"]
    assert r["wrist"]["passed"] and r["wrist"]["accuracy"] is None


def test_dynamic_synthetic_development_loop():
    case = elbow(0.5, 1.0)
    ref, scales = reference(case)
    y, tau, details = simulate(images(case), "offline")
    stats = compare(case, y, ref, scales)
    assert details["accepted"] == [180] * 3
    assert y.shape == (len(T), 21)
    assert abs(tau).max() > 1.0
    assert y[0, 13] == pytest.approx(0, abs=1e-10)
    assert abs(ref[0, 13]) > 3
    assert stats["elbow"]["passed"]
    assert stats["forearm_ax"]["passed"]
    assert stats["forearm_wy"]["passed"]


def test_published_benchmark_and_thresholds():
    import json

    from motionlab.arm_reference import CONTROL
    from motionlab.drive_report import BENCHMARK
    from motionlab.drive_test import CHANNELS, MODES, TOLERANCES

    report = json.loads(BENCHMARK.read_text())
    assert report["series"] == "control" and report["external"] is False
    assert list(report["results"]) == [case.name for case in CONTROL]
    for case in CONTROL:
        ref, scales = reference(case)
        group = report["results"][case.name]
        assert list(group) == list(MODES)
        for details in group.values():
            assert list(details["channels"]) == list(CHANNELS)
            assert np.all(np.array(details["max_torque_Nm"]) <= [65, 35, 8])
            for j, key in enumerate(CHANNELS):
                m = details["channels"][key]
                if np.ptp(ref[2000:, j]) <= TOLERANCES[j]:
                    assert m["tolerance"] == TOLERANCES[j]
                    assert m["accuracy"] is None
                    assert m["passed"] == (m["maximum"] <= m["tolerance"])
                else:
                    nrmse = m["rmse"] / scales[j]
                    assert m["scale"] == pytest.approx(scales[j])
                    assert m["accuracy"] == pytest.approx(max(0, 100 * (1 - nrmse)))
                    assert m["passed"] == (nrmse <= 0.10)
