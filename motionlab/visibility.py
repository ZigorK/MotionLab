"""Доступность сегментов правой руки по исходным точкам, без команд приводам."""

import argparse
import json
from pathlib import Path

import numpy as np

from .lift import MAX_GAP, longest_hold, projected_angles


def observed(row, size):
    """Каждый угол доступен только при достоверных концах нужных звеньев."""
    if row["points"] is None:
        return np.nan, np.nan
    a = np.asarray(row["points"])[[12, 14, 16]]
    xy = a[:, :2]
    ok = (
        np.isfinite(a).all(axis=1)
        & (a[:, 3] >= 0.55)
        & (xy >= 0).all(axis=1)
        & (xy < size).all(axis=1)
    )
    if not ok[:2].all() or np.linalg.norm(xy[1] - xy[0]) < 4:
        return np.nan, np.nan
    angles = projected_angles(xy) if ok[2] else None
    if angles:
        return angles
    x, y = xy[1] - xy[0]
    return np.degrees(np.arctan2(-x, y)), np.nan


def measure(rows, start, size):
    rows = [r for r in rows if 0 <= r["received"] - start < 32]
    t = np.array([r["received"] - start for r in rows])
    if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Нет кадров с последовательными метками")
    shoulder, elbow = np.array([observed(r, size) for r in rows]).T
    high = (shoulder >= 70) & (shoulder <= 110)
    straight = high & (elbow <= 25)
    full = np.array([r["target"] is not None for r in rows])

    def stats(mask):
        valid = mask & np.isfinite(shoulder)
        return {
            "frames": int(mask.sum()),
            "upper": int(valid.sum()),
            "through_wrist": int((mask & np.isfinite(elbow)).sum()),
            "complete_target": int((mask & full).sum()),
            "peak_deg": float(max(shoulder[valid])) if valid.any() else None,
            "high_s": longest_hold(t, mask & high),
            "high_straight_s": longest_hold(t, mask & straight),
        }

    report = {
        "analysis": "descriptive_2d",
        "overall": stats(t >= 0),
        "windows": [stats((t >= i) & (t < i + 8)) for i in range(0, 32, 8)],
    }
    return report, np.column_stack([t, shoulder, elbow, full])


def analyze(root):
    from matplotlib.figure import Figure

    root = Path(root)
    if not json.loads((root / "settings.json").read_text())["right"]:
        raise ValueError("Нужна запись правой руки")
    size = json.loads((root / "camera.json").read_text())["size"]
    start = json.loads((root / "guided.json").read_text())["first_cue_monotonic"]
    with (root / "frames.jsonl").open() as f:
        report, data = measure(map(json.loads, f), start, size)
    (root / "visibility.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    np.savetxt(
        root / "visibility.csv",
        data,
        delimiter=",",
        comments="",
        header="received_s,shoulder_deg,elbow_deg,complete_target",
    )
    gaps = np.flatnonzero(np.diff(data[:, 0]) > MAX_GAP) + 1
    t, sh, el, full = np.insert(data, gaps, np.nan, axis=0).T
    fig = Figure(figsize=(11, 6), layout="constrained")
    top, mid, lower = fig.subplots(3, 1, sharex=True, height_ratios=[2, 1.4, 1])
    top.axhspan(70, 110, color="#d8f1e4")
    top.plot(t, sh, color="#126e68")
    top.set_ylabel("Подъём плеча, °")
    mid.axhspan(0, 25, color="#d8f1e4")
    mid.plot(t, el, color="#384f94")
    mid.set_ylabel("Сгибание локтя, °")
    for j, (valid, color) in enumerate(
        [
            (full == 1, "#b65319"),
            (np.isfinite(el), "#384f94"),
            (np.isfinite(sh), "#126e68"),
        ]
    ):
        lower.scatter(t[valid], np.full(valid.sum(), j), color=color, marker="|", s=90)
    lower.set(
        yticks=[0, 1, 2],
        yticklabels=["Полная цель", "До запястья", "До локтя"],
        ylim=(-0.6, 2.6),
        xlabel="Время получения кадра от первой команды, с",
    )
    for ax in (top, mid, lower):
        ax.set_xticks(np.arange(0, 33, 2))
        ax.set_xlim(0, 32)
        ax.grid(alpha=0.18)
        for i in (8, 16, 24):
            ax.axvline(i, color="#737d8c", ls="--")
    fig.suptitle("Правая рука   /   Проекции по видимым точкам за четыре интервала")
    fig.savefig(root / "visibility.png", dpi=140)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(analyze(parser.parse_args().folder))
