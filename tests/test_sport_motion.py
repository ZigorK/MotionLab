from dataclasses import replace

import numpy as np
import pytest

from motionlab.sport.catalog import CATALOG, builtin, choices
from motionlab.sport.compare import compare, evaluate
from motionlab.sport.motion import Rep, segments, standard


def test_all_references_and_timing():
    for ex in CATALOG:
        for k, _ in choices(ex, 1):
            ref = standard(ex, 1, k)
            r = Rep.load(ref["people"][0][0])
            assert compare(ex, r, r)["score"] == pytest.approx(100)
            slow = replace(r, time=r.time * 2)
            data = compare(ex, slow, r)
            assert data["shape"] == pytest.approx(100) and data["tempo"] < 95
            assert np.min(np.diff(data["alignment"], axis=0)) >= 0
    with pytest.raises(ValueError):
        evaluate("jab", [[], []], standard("jab", 1))


def test_scale_mirror_and_long_gap():
    t, p, a, m = builtin("jab", 1)
    r = segments("jab", t, p[:, 0])[0]
    p[:, :, :, :2] *= [-3, 3]
    p[:, :, :, :2] += 6000
    q = segments("jab", t, p[:, 0])[0]
    assert compare("jab", q, r)["score"] == pytest.approx(100)
    p[40:65, :, 15, 3] = 0
    assert not segments("jab", t, p[:, 0])


def test_pair():
    ref = standard("jacks", 2)
    a, b = [[Rep.load(r) for r in group] for group in ref["people"]]
    assert len(a) == len(b) == 2
    sim = evaluate("jacks", [a, [replace(r, time=r.time + 0.25) for r in b]], ref)
    assert len(sim["sync"]) == 2 and all(r["issue"] for r in sim["sync"])


def test_guard_error_only_and_no_score_on_missing():
    from motionlab.sport.advice import annotated

    t, p, a, m = builtin("jab", 1)
    # Opposite wrist 0.3 torso lengths lower, no other changes.
    spine = np.linalg.norm(
        (p[:, 0, 11:13, :2] - p[:, 0, 23:25, :2]).mean(axis=1), axis=1
    )
    p[:, 0, 16, 1] += spine * 0.30
    refs = standard("jab", 1)
    out = annotated(evaluate("jab", [segments("jab", t, p[:, 0])], refs))
    r = out["people"][0][0]
    assert [m["name"] for m in r["metrics"] if m["issue"]] == ["Высота второй кисти"]
    assert r["focus"]["value"] - r["focus"]["target"] == pytest.approx(-30)
    assert "выше" in r["focus"]["advice"]
    assert annotated(evaluate("jab", [[]], refs))["scores"] == [None]


def test_timing_only():
    from motionlab.sport.advice import annotated

    refs = standard("cross", 1)
    r = Rep.load(refs["people"][0][0])
    t = r.time.copy()
    t[r.peak :] = t[r.peak] + 3 * (t[r.peak :] - t[r.peak])
    x = annotated(evaluate("cross", [[replace(r, time=t)]], refs))["people"][0][0]
    assert x["shape"] == pytest.approx(100)
    assert x["focus"]["phase"] == "Возврат"
    assert x["focus"]["name"] == "Время возврата"


def test_peak_and_boundaries_fixed_even_on_plateau():
    r = Rep.load(standard("jab", 1)["people"][0][0])
    x = r.values.copy()
    x[1 : r.peak, 0] = r.values[0, 0]
    shifted = replace(r, values=x)
    ab = np.asarray(compare("jab", shifted, r)["alignment"])
    assert ab[[0, 20, -1], 1] == pytest.approx(r.times())
    assert np.min(np.diff(ab, axis=0)) >= 0
