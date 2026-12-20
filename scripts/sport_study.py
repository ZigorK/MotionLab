"""Sensitivity of the projected features. Requires the original approved CMU C3D files.
Run python -m scripts.sport_study runs/sport from the checkout.
"""

import json
import sys
from pathlib import Path

import numpy as np

from motionlab.sport.catalog import builtin, samples
from motionlab.sport.compare import compare
from motionlab.sport.motion import segments
from scripts.cmu_sport import extract, load


def project(data, actor, item, yaw):
    a = np.radians(yaw)
    # Orthographic projection, vertical axis Z. Rotation around Z alters which
    # combination of the measured X,Y is visible. No learned 3D reconstruction.
    basis = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    raw = extract(
        {k: v @ basis.T for k, v in data.items()}, actor, item["first"], item["stop"]
    )
    pose = np.zeros((item["stop"] - item["first"], 33, 4))
    for k, v in raw.items():
        pose[:, int(k), :2] = v
        pose[:, int(k), 3] = 1
    return pose


def study(folder):
    boxing = load(
        folder,
        "14_01",
        "45555aca18f6ef9a89fa857bcb8bdc12732faf6d8b06b96f55530c1c1be7f3ca",
    )
    pair = load(
        folder,
        "22_16",
        "2b67f1eb52f69e8e7705bf67d2a9ccfdd6a7e63734144ac77f38296fd8fd401f",
    )
    cases = {}
    for ex in ("jab", "cross", "jacks"):
        t, p, _, _ = builtin(ex, 1)
        ref = segments(ex, t, p[:, 0])
        base = np.array([r.times() for r in ref])

        def trial(ts, pose):
            found = segments(ex, ts, pose)
            scores = []
            if len(found) == len(ref) and np.all(
                abs(np.array([r.times() for r in found])[:, 1] - base[:, 1]) < 0.15
            ):
                scores = [
                    compare(ex, r, ideal)["score"]
                    for r, ideal in zip(found, ref, strict=True)
                ]
            return {"reps": len(found), "scores": [round(v, 3) for v in scores]}

        item = samples()[ex]
        data, actor = (pair, "justin") if ex == "jacks" else (boxing, "Justin_5")
        angles = {}
        for angle in (-45, -30, -15, 0, 15, 30, 45):
            pose = project(data, actor, item, angle)
            if angle == 0:
                np.testing.assert_array_equal(pose, p[:, 0])
            angles[angle] = trial(t, pose)
        freq = {}
        for rate in (20, 30, 60, 120):
            step = 120 // rate
            freq[rate] = [trial(t[k::step], p[k::step, 0]) for k in range(step)]
        other_t, other_p, _, _ = builtin(ex, 1, ex + "2")
        different = segments(ex, other_t, other_p[:, 0])
        cases[ex] = dict(
            yaw_degrees=angles,
            rate_offsets=freq,
            other_sample_scores=[
                round(compare(ex, x, y)["score"], 3)
                for x, y in zip(different, ref, strict=True)
            ],
        )
    return cases


if __name__ == "__main__":
    print(json.dumps(study(Path(sys.argv[1])), indent=2, allow_nan=False))
