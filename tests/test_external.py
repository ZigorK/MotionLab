import numpy as np
import pytest

from motionlab.experiments import Config, export, run
from motionlab.external import compare, sync


def test_gaps():
    ts = np.array([0.0, 0.1, 0.5, 0.6])
    t = np.arange(13) / 20
    mask, a = sync(t, ts, ts[:, None], 0.15)
    assert not mask[5] and mask.sum() == 6
    np.testing.assert_allclose(a[:, 0], t[mask])


def test_import_synthetic(tmp_path):
    path = tmp_path / "run"
    export(path, run(Config(mode="spin", seconds=1)))
    ts = np.arange(100) * 10 + 500
    csv = tmp_path / "test.csv"
    np.savetxt(
        csv,
        np.column_stack([ts, np.tile([0, 2 * 180 / np.pi, 0], (100, 1))]),
        delimiter=",",
        header="ms,x,y,z",
    )
    rot = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    _a, r = compare(path, csv, "deg/s", -0.5, rot, [0.15, 0, 0], 3, time_unit="ms")
    assert r["metrics"]["wz"]["rmse"] < 0.01
    with pytest.raises(ValueError):
        compare(path, csv, "deg/s", -0.5, rot, [0, 0, 0], 3)


def test_arm_import_with_offset_and_mount(tmp_path, monkeypatch):
    from pathlib import Path

    from motionlab.arm import LENGTHS
    from motionlab.electronics import Profile
    from motionlab.session import motion

    monkeypatch.chdir(tmp_path)
    config = Config(seconds=0.4, profile=Profile(ideal=True))
    options = {
        "source": "exercise",
        "preview": False,
        "kin": False,
        "lengths": LENGTHS,
        "right": True,
        "config": config,
        "exercise": "curl",
        "coeff": None,
    }
    root = Path(
        motion(options, lambda f: None, lambda: False, lambda: False, lambda: False)
    )
    sample = np.loadtxt(root / "forearm.csv", delimiter=",", skiprows=1)
    # Синтетическая проверка только импорта. Внешние оси повернуты, начало сдвинуто.
    data = tmp_path / "gyro.csv"
    with data.open("w", encoding="utf-8-sig") as f:
        f.write('"Time (s)";"X";"Y";"Z";"Absolute"\n')
        for t, x, y, z in sample[:, [0, 4, 5, 6]]:
            f.write(f"{t + 1.5};{y};{-x};{z};0\n".replace(".", ","))
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    args = (root, data, "rad/s", -1.5, rot, [0, 0, -0.208], 3)
    aligned, report = compare(*args, segment="forearm", stage="raw")
    assert report["segment"] == "forearm" and not report["source_verified"]
    assert report["coverage"] > 0.95
    assert np.max(abs(aligned[:, 7:])) < 1e-10
    assert report["metrics"]["wy"]["rmse"] < 1e-10
    with pytest.raises(ValueError, match="Положение"):
        compare(*args, segment="hand")


def test_csv_rejects_bad_rows(tmp_path):
    from motionlab.external import read_xyz

    path = tmp_path / "bad.csv"
    path.write_text("t,x,y,z\n0,1,2\n")
    with pytest.raises(ValueError):
        read_xyz(path)
    with pytest.raises(ValueError):
        sync(np.arange(4), np.array([0, 1, 2, np.inf]), np.ones((4, 3)), 1.0)
