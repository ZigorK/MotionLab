import numpy as np
import pytest
from motionlab.sport.catalog import builtin
from motionlab.sport.motion import segments, standard
from motionlab.sport.compare import compare
from motionlab.sport.people import Athlete
from motionlab.sport.quality import pose_quality


@pytest.mark.parametrize("ex", ["pushup", "pullup"])
def test_cycles_and_refusal(ex):
    t, p, a, m = builtin(ex, 1)
    p = p[:, 0]
    with pytest.raises(ValueError):
        standard(ex, 2)
    (r,) = segments(ex, t, p)
    assert 0 < r.times()[0] < r.times()[1] < r.times()[2] < t[-1]
    assert (
        len(segments(ex, np.arange(len(t) * 3) / m["rate"], np.tile(p, (3, 1, 1)))) == 3
    )
    assert not segments(ex, t[: len(t) // 2], p[: len(t) // 2])
    assert not segments(ex, t * 3, p)
    assert not segments(ex, t, np.repeat(p[:1], len(t), axis=0))
    (personalized,) = segments(ex, t, p, Athlete(upper=36, forearm=26))
    assert not np.isclose(
        r.values[r.peak, 0], personalized.values[personalized.peak, 0]
    )
    p[:, :, :2] *= [-2, 2]
    (mirrored,) = segments(ex, t, p)
    assert compare(ex, mirrored, r)["score"] == pytest.approx(100)
    p[len(t) // 2, 15:17, 3] = 0
    if ex == "pushup":
        (rep,) = segments(ex, t, p)
        assert t[len(t) // 2] not in rep.time
        p[40:54, 15:17, 3] = 0
    assert not segments(ex, t, p)
    assert pose_quality(ex, a[0], p[len(t) // 2], (1440, 1080))


def test_push_hip():
    t, p, *_ = builtin("pushup", 1)
    (r,) = segments("pushup", t, p[:, 0])
    assert r.symmetry is None
    p[:, 0, 23:25, 1] += 20
    (b,) = segments("pushup", t, p[:, 0])
    metric = compare("pushup", b, r)["metrics"][2]
    assert metric["issue"] and metric["value"] > metric["target"]


def test_pull_swing_and_legs():
    t, p, *_ = builtin("pullup", 1)
    (r,) = segments("pullup", t, p[:, 0])
    assert r.symmetry
    p[:, 0, 23:25, 0] += 75 * np.sin(np.pi * t / 6)[:, None]
    p[:, 0, 27:29, 0] -= 50 * np.sin(np.pi * t / 6)[:, None]
    (b,) = segments("pullup", t, p[:, 0])
    assert {"Раскачивание", "Движение ног"} <= {
        m["name"] for m in compare("pullup", b, r)["metrics"] if m["issue"]
    }


@pytest.mark.parametrize("ex", ["pushup", "pullup"])
def test_feedback_and_confidence(ex):
    from dataclasses import replace
    from motionlab.sport.advice import annotated, overview
    from motionlab.sport.compare import evaluate
    from motionlab.sport.motion import Rep

    ref = standard(ex, 1)
    r = Rep.load(ref["people"][0][0])
    x = r.values.copy()
    x[:, 0] *= 0.50
    changed = replace(r, values=x)
    rows = annotated(evaluate(ex, [[changed, changed]], ref))["people"][0]
    tips, good = overview(rows)
    assert len(tips) == 1 and good
    m = tips[0][2]
    assert m["value"] < m["target"] and m["advice"]
    assert m["phase"] in ("Нижняя точка", "Верхняя точка")
    assert not overview([compare(ex, r, r)])[0]
    assert not overview([compare(ex, replace(changed, confidence=0.51), r)])[0]


def test_projection_symmetry_when_visible():
    from motionlab.sport.advice import overview

    t, p, *_ = builtin("pullup", 1)
    (r,) = segments("pullup", t, p[:, 0])
    p[:, 0, 11, 1] += 60 * np.sin(np.pi * t / 6)
    (b,) = segments("pullup", t, p[:, 0])
    assert "Симметрия" in [
        item[2]["name"] for item in overview([compare("pullup", b, r)])[0]
    ]


def test_isolated_ankle_outlier_vs_moving_support():
    t, p, *_ = builtin("pushup", 1)
    p[17, 0, 27, 0] -= 62
    assert len(segments("pushup", t, p[:, 0])) == 1
    p[18:26, 0, 27, 0] -= 62
    assert not segments("pushup", t, p[:, 0])


@pytest.mark.parametrize("ex", ["pushup", "pullup"])
def test_user_template_and_history(ex, tmp_path):
    from motionlab.sport.pipeline import Capture, reference, analyze
    from motionlab.sport.store import Store

    t, p, people, m = builtin(ex, 1)
    cap = Capture(t, p, dict(ok=True, coverage=[1.0], fps=m["rate"]), dict(path="demo"))
    db = Store(tmp_path)
    ref = reference(cap, ex, people, "Тренер")
    key = db.put("references", ref)
    res = analyze(cap, ex, people, db.get("references", key))
    assert res["ref_id"] == key
    result = db.get("history", db.put("history", res))
    assert result["scores"] == pytest.approx([100])
    assert result["people"][0][0]["focus"] is None


@pytest.mark.parametrize("ex", ["pushup", "pullup"])
def test_pair_needs_paired_reference(ex):
    from motionlab.sport.pipeline import Capture, reference, analyze
    from motionlab.sport.catalog import choices

    t, p, people, m = builtin(ex, 1)
    assert not choices(ex, 2)
    both = np.repeat(p, 2, axis=1)
    both[:, 1, :, 0] += 800
    cap = Capture(
        t, both, dict(ok=True, coverage=[1.0, 1.0], fps=m["rate"]), dict(path="pair")
    )
    people.append(Athlete(name="B"))
    ref = reference(cap, ex, people, "Пара")
    assert len(ref["people"]) == 2
    with pytest.raises(ValueError):
        analyze(cap, ex, people, standard(ex, 1))
    outcome = analyze(cap, ex, people, ref)
    assert outcome["scores"] == pytest.approx([100, 100])
    assert len(outcome["sync"]) == 1 and not outcome["sync"][0]["issue"]


def test_pushup_live_sparse_inference_and_missing_knees():
    t, p, people, _ = builtin("pushup", 1)
    p = p[:, 0]
    p[:, 25:27, 3] = 0
    assert not pose_quality("pushup", people[0], p[10], (720, 406))
    assert len(segments("pushup", t[::3], p[::3], preview=True)) == 1
    assert not segments("pushup", t[::3], p[::3])
    assert len(segments("pushup", t[::2], p[::2])) == 1
    assert not segments("pushup", t[:48:3], p[:48:3], preview=True)


def test_pushup_reference_with_setup_and_dropped_frames(monkeypatch):
    from types import SimpleNamespace

    from motionlab.sport import pipeline
    from motionlab.sport.video import Clip

    _, p, people, m = builtin("pushup", 1)
    p[23:25] = 0
    poses = np.concatenate([np.zeros_like(p), p, np.zeros_like(p)])
    clip = Clip("test", 720, 406, "raw", m["rate"], 10, 0, 0, len(poses), False)
    image = np.random.default_rng(42).integers(0, 255, (406, 720, 3), dtype=np.uint8)

    def frames(*args):
        for i in range(len(poses)):
            yield SimpleNamespace(time=i / m["rate"], image=image, size=(720, 406))

    monkeypatch.setattr(pipeline, "frames", frames)
    model = SimpleNamespace(
        detect_all=lambda _, stamp: poses[round(stamp * m["rate"])].copy(),
        close=lambda: None,
    )
    cap = pipeline.scan(clip, "pushup", people, model=model)
    assert cap.quality["coverage"][0] < 0.6
    ref = pipeline.reference(cap, "pushup", people, "Мой образец")
    assert len(ref["people"][0]) == 1
    assert len(pipeline.analyze(cap, "pushup", people, ref)["people"][0]) == 1
    poses[:] = 0
    empty = pipeline.scan(clip, "pushup", people, model=model)
    with pytest.raises(ValueError):
        pipeline.reference(empty, "pushup", people, "Пусто")


def test_pushup_raised_ankle_requires_visible_stationary_toe():
    t, poses, people, _ = builtin("pushup", 1)
    p = poses[:, 0]
    p[:, 27, 1] = p[:, 15, 1] - 96
    assert not segments("pushup", t, p)
    p[:, 31] = p[:, 27]
    p[:, 31, 1] += 42
    assert len(segments("pushup", t, p)) == 1
    assert len(segments("pushup", t[::3], p[::3], preview=True)) == 1
    from motionlab.sport.motion import prepare_reference

    assert len(prepare_reference("pushup", t, poses, people, {})["people"][0]) == 1
    p[30:50, 31, 0] += 65
    assert not segments("pushup", t, p)


def test_front_pushup_template_without_legs(tmp_path):
    from motionlab.sport.front_pushup import arms, cycles
    from motionlab.sport.motion import Rep
    from motionlab.sport.pipeline import Capture, reference
    from motionlab.sport.store import Store

    t = np.arange(61) / 30
    down = np.sin(np.pi * t / 2) ** 2
    p = np.zeros((len(t), 33, 4))
    for j, sign in enumerate((1, -1)):
        p[:, 11 + j, 0] = 320 + sign * 60
        p[:, 13 + j, 0] = 320 + sign * (60 + 65 * down)
        p[:, 15 + j, 0] = 320 + sign * 52
        p[:, 11 + j, 1] = 80 + 120 * down
        p[:, 13 + j, 1] = 160 + 55 * down
        p[:, 15 + j, 1] = 240
    p[:, 11:17, 3] = 0.95
    p = np.array([arms(row, (640, 360)) for row in p])
    (rep,) = cycles(t, p)
    assert abs(rep.times()[1] - 1) < 0.05
    cap = Capture(
        t, p[:, None], {"ok": True, "front": True}, {"path": "test"}, front_reps=[rep]
    )
    db = Store(tmp_path)
    ref = reference(cap, "pushup", [Athlete()], "Спереди")
    key = db.put("references", ref)
    other = Rep.load(db.get("references", key)["people"][0][0])
    assert len(compare("pushup", rep, other)["metrics"]) == 3
    side = Rep.load(standard("pushup", 1)["people"][0][0])
    mixed = compare("pushup", side, other)
    assert mixed["shape"] is None
    assert all(m["name"].startswith("Время") for m in mixed["metrics"])
    assert not cycles(t, np.repeat(p[:1], len(t), axis=0))
    p[:, 15, 3] = 0
    assert not cycles(t, p)
