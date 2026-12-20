"""Локальная проверка скорости файла и качества. Не открывает видеоустройства."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import ROOT
from .catalog import CATALOG, choices
from .motion import standard
from .people import Athlete
from .pipeline import analyze, reference, scan
from .video import frames, inspect


def measure(path, ex, count, start=0, end=None, progress=None, cancel=lambda: False):
    clip = inspect(path)
    t0 = perf_counter()
    ts = []
    for frame in frames(clip, start, end):
        if cancel():
            raise InterruptedError
        ts.append(frame.time)
    elapsed = perf_counter() - t0
    people = [Athlete() for _ in range(count)]
    cap = scan(clip, ex, people, start, end, progress=progress, cancel=cancel)
    if not np.allclose(ts, cap.t):
        raise ValueError("Разные временные сетки при повторном чтении")
    report = dict(
        count=count,
        ex=ex,
        codec=clip.codec,
        resolution=[clip.width, clip.height],
        decoded_hz=len(ts) / elapsed,
        quality=cap.quality,
    )
    if cap.quality["ok"]:
        paired_only = not choices(ex, count)
        template = (
            reference(cap, ex, people, "Проверка чтения")
            if paired_only
            else standard(ex, count)
        )
        report["reference"] = "same_file" if paired_only else "builtin"
        out = analyze(cap, ex, people, template)
        report.update(
            reps=list(map(len, out["people"])),
            scores=out["scores"],
            sync=len(out["sync"]),
        )
        if all(out["people"]):
            refs = reference(cap, ex, people, "Проверка чтения")
            own = analyze(cap, ex, people, refs)
            report["same_file_control"] = own["scores"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?", default=ROOT / "sample.webm")
    parser.add_argument("--exercise", default="jacks", choices=list(CATALOG))
    parser.add_argument("--people", type=int, choices=[1, 2], default=1)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float)
    a = parser.parse_args()
    print(
        json.dumps(
            measure(a.video, a.exercise, a.people, a.start, a.end),
            ensure_ascii=False,
            indent=2,
        )
    )
