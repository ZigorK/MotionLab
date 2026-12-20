"""Extract only measured 2D landmark tracks from the verified DVIDS videos."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from motionlab.sport import ROOT
from motionlab.sport.motion import prepare_reference
from motionlab.sport.people import Athlete
from motionlab.sport.pipeline import scan
from motionlab.sport.video import inspect

SOURCES = {
    "pushup": (
        "demo.mp4",
        "6b880af97842a8f29310784d64f0920fb8865a30e93ad7f1ccf0a29fa1bbe55e",
        "283728/push-up-demonstration",
        "Andrea Perez",
        48.25,
        51.4,
    ),
    "pullup": (
        "pft.mp4",
        "0da720144cbc4f0a30a076255f6da895aaaed4974287cf641050db3881f49438",
        "877400/pft-prep-perfect-pull-ups",
        "Symira Bostic",
        7.4,
        13.4,
    ),
}


def extract(folder):
    data = {}
    for ex, (name, digest, url, author, start, stop) in SOURCES.items():
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
        cap = scan(inspect(path), ex, [Athlete()], start, stop)
        print(ex, cap.quality)
        if not cap.quality["ok"] or min(cap.quality["coverage"]) < 1:
            raise ValueError("Check visibility")
        time = cap.t - cap.t[0]
        prepare_reference(ex, time, cap.poses, [Athlete()], {})
        data[ex] = dict(
            name=author + " · DVIDS",
            source="https://www.dvidshub.net/video/" + url,
            first=start,
            stop=stop,
            rate=cap.quality["fps"],
            sha256=digest,
            note="Демо по видео DVIDS, Public Domain. Проекция MediaPipe. Темп относится к монтажу видео.",
            time=time.tolist(),
            points={
                str(i): np.round(
                    cap.poses[:, 0, i].astype(float) * [1, 1, 0, 1], 4
                ).tolist()
                for i in [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
            },
        )
    (ROOT / "motionlab/sport/calisthenics.json").write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
