"""BROAD, Laidig et al., Data 2021, doi:10.3390/data6070072, CC BY 4.0."""

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.spatial.transform import Rotation

from .dsp import orientation, vqf_orientation

REV = "7e2f8189bb4a3ac91eae32c69b6bc87f08a6e2ad"


def evaluate(acc, gyr, fs, quat, movement):
    pred = np.array(list(orientation(np.column_stack([acc, gyr]), fs)))
    v = Rotation.from_quat(
        np.roll(vqf_orientation(acc, gyr, fs), -1, axis=1)
    ).as_matrix()
    return {
        name: score(a, quat, movement, fs)
        for name, a in [("complementary", pred), ("vqf", v)]
    }


def score(pred, quat, movement, fs):
    keep = movement.astype(bool) & np.isfinite(quat).all(axis=1)
    true = Rotation.from_quat(np.roll(quat[keep], -1, axis=1)).as_matrix()
    dot = (pred[keep, 2, :] * true[:, 2, :]).sum(axis=1)
    err = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    return dict(
        n=len(err),
        movement=int(movement.sum()),
        fs=float(fs),
        rmse_deg=float(np.mean(err**2) ** 0.5),
        mae_deg=float(err.mean()),
        p95_deg=float(np.percentile(err, 95)),
        max_deg=float(err.max()),
    )


def main():
    root = Path("runs/broad")
    root.mkdir(exist_ok=True, parents=True)
    results = {}
    for i, (name, sha) in json.loads(Path("benchmarks/broad.json").read_text()).items():
        p = root / (i + ".mat")
        if not p.exists():
            url = (
                f"https://raw.githubusercontent.com/dlaidig/broad/{REV}/data_mat/{name}"
            )
            with urllib.request.urlopen(url, timeout=60) as f:
                data = f.read()
        else:
            data = p.read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != sha:
            raise ValueError("Неверная контрольная сумма " + name)
        if not p.exists():
            p.write_bytes(data)
        a = loadmat(p, squeeze_me=True)
        results[name] = evaluate(
            a["imu_acc"], a["imu_gyr"], a["sampling_rate"], a["opt_quat"], a["movement"]
        )
        print(name, results[name], flush=True)
        (root / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
