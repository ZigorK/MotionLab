import json
import numpy as np
from motionlab.session import motion
from motionlab.experiments import Config
from motionlab.arm import LENGTHS


def test_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    o = dict(
        source="exercise",
        preview=False,
        kin=False,
        lengths=LENGTHS,
        right=True,
        config=Config(seconds=0.2),
        exercise="curl",
        coeff=None,
    )
    from pathlib import Path

    run = lambda: Path(
        motion(o, lambda f: None, lambda: False, lambda: False, lambda: False)
    )
    root = run()
    a = np.loadtxt(root / "hand.csv", delimiter=",", skiprows=1)
    assert a.shape == (33, 19)
    o["source"] = str(root / "frames.jsonl")
    root2 = run()
    assert (root2 / "hand.csv").read_bytes() == (root / "hand.csv").read_bytes()
    r = json.loads((root / "tracking.json").read_text())
    assert r["tracked"] == 6 and r["tip_rmse_m"] > 0
