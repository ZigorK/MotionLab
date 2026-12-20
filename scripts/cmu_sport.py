"""Из оптических C3D CMU в координаты вида сбоку (бокс) и спереди (прыжки).
Аргумент — папка с оригинальными 14_01.c3d и 22_16.c3d. Только для разработчика.
"""

from pathlib import Path
import sys, hashlib, json
import ezc3d
import numpy as np


def load(folder, name, sha):
    path = folder / (name + ".c3d")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    c = ezc3d.c3d(str(path))
    assert c["header"]["points"]["frame_rate"] == 120
    labels = c["parameters"]["POINT"]["LABELS"]["value"]
    return {
        k: v
        for k, v in zip(
            labels,
            c["data"]["points"][:3].transpose(1, 2, 0)[: len(labels)],
            strict=True,
        )
    }


def extract(data, actor, first, last):
    def marker(k):
        return data[actor + ":" + k][first:last, :]

    pts = {}
    for i, side in enumerate("LR"):

        def m(key):
            return marker(side + key)

        pts[11 + i] = m("SHO")
        pts[13 + i] = m("ELB")
        pts[15 + i] = (m("WRA") + m("WRB")) / 2
        pts[19 + i] = m("FIN")
        pts[23 + i] = (m("FWT") + m("BWT")) / 2
        pts[25 + i] = m("KNE")
        pts[27 + i] = m("ANK")
    pts[0] = (marker("LFHD") + marker("RFHD")) / 2
    return {
        str(k): np.round(np.stack((v[:, 0], -v[:, 2]), axis=1), 1).tolist()
        for k, v in pts.items()
    }


def build(folder):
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
    for key, first, last, side in [
        ("jab", 3864, 3967, 0),
        ("jab2", 3012, 3114, 0),
        ("cross", 3478, 3580, 1),
        ("cross2", 3275, 3376, 1),
        ("jacks", 96, 409, None),
    ]:
        is_pair = side is None
        name = "22_16" if is_pair else "14_01"
        tracks = (
            [extract(pair, k, first, last) for k in ("justin", "Rory")]
            if is_pair
            else [extract(boxing, "Justin_5", first, last)]
        )
        cases[key] = dict(
            source=f"https://mocap.cs.cmu.edu/subjects/{name[:2]}/{name}.c3d",
            trial=name,
            first=first,
            stop=last,
            rate=120,
            side=side,
            tracks=tracks,
        )
    dest = Path(__file__).resolve().parents[1] / "motionlab/sport/cmu.json"
    dest.write_text(json.dumps(cases, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
