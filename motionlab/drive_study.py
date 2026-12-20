"""Дополнительные контрольные задания по CONTROL_PROTOCOL.md, версия 2."""

import json
from dataclasses import asdict
from pathlib import Path

from .arm_reference import Trial, elbow
from .drive_test import run_trial
from .session import folder

BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "drive_control2.json"
MODES = ("position", "predict", "smooth", "offline")
JOINTS = ((0.35, 0.50, 0.20), (0.25, 0.75, 1.25))
CASES = (
    *(elbow(hz, 0.60) for hz in (0.25, 1, 1.5, 2)),
    Trial("combined", *JOINTS),
    Trial("noise", *JOINTS, noise_px=1.0),
    Trial("gap", *JOINTS, dropout=True),
)


def run():
    root = folder()
    root.mkdir(parents=True)
    print(root, flush=True)
    report = {
        "series": "control2",
        "external": False,
        "cases": [asdict(c) for c in CASES],
        "results": {c.name: run_trial(c, root, MODES) for c in CASES},
    }
    (root / "drives.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return root


if __name__ == "__main__":
    run()
