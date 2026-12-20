"""Локализация пиков идеальных IMU по интервалам команд в динамической записи."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from .arm import PARTS
from .experiments import AXES
from .session import folder


def intervals(frames, imu, start=None):
    """Ровно один интервал [команда, следующая команда) на кадр с продолжением."""
    ticks = np.rint([f["sim_s"] * 1000 for f in frames]).astype(int)
    if (
        len(ticks) < 2
        or ticks[0] != 0
        or np.any(np.diff(ticks) <= 0)
        or imu.shape != (ticks[-1], 19)
        or not np.isfinite(imu).all()
        or not np.allclose(imu[:, 0], np.arange(len(imu)) * 0.001, rtol=0, atol=1e-8)
    ):
        raise ValueError(
            "Нужна непрерывная запись ideal.csv с шагом 1 мс и последовательными кадрами"
        )
    forces = imu[:, 1:].reshape(-1, 3, 6)[:, :, :3]
    norms = np.linalg.norm(forces, axis=2)
    for i, (a, b) in enumerate(itertools.pairwise(ticks)):
        f = frames[i]
        if start is not None and not 0 <= f["received"] - start < 32:
            continue
        present = np.asarray(f["observed"], bool)
        previous = np.asarray(frames[i - 1]["observed"], bool) if i else present
        restored = present & ~previous
        for j, part in enumerate(PARTS):
            v = norms[a:b, j]
            k = int(v.argmax())
            force = forces[a:b, j]
            yield {
                "frame": i,
                "segment": part,
                "sim_s": a / 1000,
                "duration_ms": b - a,
                "observed": "".join(map(str, present.astype(int))),
                "restored": "".join(map(str, restored.astype(int))),
                "first_norm_m_s2": v[0],
                "peak_norm_m_s2": v[k],
                "peak_after_ms": k,
                "max_axis_m_s2": np.max(abs(force)),
                "jump_m_s2": np.linalg.norm(force[0] - forces[a - 1, j]) if a else None,
            }


def analyze(source):
    source = Path(source)
    with (source / "frames.jsonl").open() as stream:
        frames = [
            {k: row[k] for k in ("sim_s", "received", "observed")}
            for row in map(json.loads, stream)
        ]
    with (source / "ideal.csv").open() as stream:
        if next(csv.reader(stream)) != ["time_s"] + [
            f"{b}_{v}" for b in PARTS for v in AXES
        ]:
            raise ValueError("Неизвестный порядок каналов IMU")
        imu = np.loadtxt(stream, delimiter=",", ndmin=2)
    guided = source / "guided.json"
    start = (
        json.loads(guided.read_text())["first_cue_monotonic"]
        if guided.exists()
        else None
    )
    rows = list(intervals(frames, imu, start))
    if not rows:
        raise ValueError("Нет полных интервалов команд в заданном окне")
    profile = json.loads((source / "settings.json").read_text())["config"]["profile"]
    limit = 4 * 9.80665 if profile.get("lsm6dsox") else profile["span"][0]
    result = {
        "source": str(source),
        "external": False,
        "guided": start is not None,
        "axis_limit_m_s2": limit,
    }
    for part in PARTS:
        band = [r for r in rows if r["segment"] == part]
        high = [r for r in band if r["max_axis_m_s2"] > limit]
        peak = max(band, key=lambda x: x["peak_norm_m_s2"])
        result[part] = {
            "intervals": len(band),
            "restored": sum(r["restored"] != "000" for r in band),
            "over_range": len(high),
            "over_range_restored": sum(r["restored"] != "000" for r in high),
            "over_range_peak_first_tick": sum(r["peak_after_ms"] == 0 for r in high),
            "peak": peak,
        }
    root = folder()
    root.mkdir(parents=True)
    with (root / "intervals.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (root / "peaks.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, default=lambda v: v.item())
    )
    return root, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    path, report = analyze(parser.parse_args().run)
    print(path)
    for part in PARTS:
        m = report[part]
        peak = m["peak"]
        print(
            f"{part:8} {peak['peak_norm_m_s2']:.2f} м/с² через {peak['peak_after_ms']} мс, за диапазоном {m['over_range']}/{m['intervals']}, из них при возврате цели {m['over_range_restored']}, пик на первом шаге {m['over_range_peak_first_tick']}"
        )
