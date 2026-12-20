"""Повторный динамический расчёт правой руки по точкам записанного опыта guided."""

import argparse
import json
from pathlib import Path

import numpy as np

from .electronics import Profile
from .experiments import Config
from .guided import analyze
from .session import encode, motion
from .visibility import observed


def compare(source, result, start, size):
    """Сравнение обеих моделей с одной проекцией по исходным кадрам."""
    from matplotlib.figure import Figure

    rows = []
    previous = []
    flags = []
    with (source / "frames.jsonl").open() as a, (result / "frames.jsonl").open() as b:
        for old, new in zip(map(json.loads, a), map(json.loads, b), strict=True):
            if (
                old["time"] != new["time"]
                or old["received"] != new["received"]
                or abs(old["sim_s"] - new["sim_s"]) > 1e-8
            ):
                raise ValueError("Расхождение меток")
            t = old["received"] - start
            if 0 <= t < 32:
                previous.append(old.get("observed", [old["target"] is not None] * 3))
                flags.append([j in new.get("rejected_segments", []) for j in range(2)])
                rows.append(
                    [
                        t,
                        *observed(old, size),
                        old["target"] is not None,
                        *new["observed"],
                        *np.degrees(old["actual"]),
                        *np.degrees(new["actual"]),
                    ]
                )
    if not rows:
        raise ValueError("Нет кадров в интервале задания")
    data = np.column_stack((rows, previous, flags))
    np.savetxt(
        result / "comparison.csv",
        data,
        delimiter=",",
        comments="",
        header="t_s,shoulder_deg,flex_deg,old_full,shoulder_ok,elbow_ok,wrist_ok,old_q0_deg,old_q1_deg,old_q2_deg,new_q0_deg,new_q1_deg,new_q2_deg,old_shoulder_ok,old_elbow_ok,old_wrist_ok,upper_flag,forearm_flag",
    )
    report = {
        "frames": len(rows),
        "old_observed": np.sum(previous, axis=0).tolist(),
        "rejected_by_segment": np.sum(flags, axis=0).tolist(),
        "old_full": int(data[:, 3].sum()),
        "new_observed": data[:, 4:7].sum(0).astype(int).tolist(),
        "new_full": int(data[:, 4:7].all(axis=1).sum()),
        "reference": "2D projection, same source frames",
        "external": False,
    }
    fig = Figure(figsize=(11, 6), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True, height_ratios=[2, 1.3, 1])
    t = data[:, 0]
    for j, key in enumerate(("shoulder", "flexion")):
        ax = axes[j]
        ref = data[:, j + 1]
        ok = np.isfinite(ref)
        report[key] = {"frames": int(ok.sum())}
        ax.plot(t, ref, color="#152c4b", lw=1.6, label="По точкам камеры")
        for idx, name, label, color in [
            (7, "old", "Исходная модель", "#cd5d26"),
            (10, "new", "Пересчёт", "#008575"),
        ]:
            x = -data[:, idx] if j == 0 else abs(data[:, idx + 1])
            err = x[ok] - ref[ok]
            report[key][name + "_rmse_deg"] = (
                float(np.sqrt(np.mean(err**2))) if ok.any() else None
            )
            report[key][name + "_mae_deg"] = (
                float(np.mean(abs(err))) if ok.any() else None
            )
            report[key][name + "_max_abs_deg"] = (
                float(max(abs(err))) if ok.any() else None
            )
            ax.plot(t, x, color=color, lw=1.25, label=label)
    axes[0].set_ylabel("Подъём плеча, °")
    axes[1].set_ylabel("Сгибание локтя, °")
    axes[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    for i, color in enumerate(["#cd5d26", "#008575", "#008575", "#008575"]):
        axes[2].scatter(
            t[data[:, i + 3] == 1],
            np.full(int(data[:, i + 3].sum()), 3 - i),
            marker="|",
            color=color,
            s=55,
        )
    axes[2].set(
        yticks=[0, 1, 2, 3],
        yticklabels=["Кисть", "Локоть", "Плечо", "Исходная цель"],
        ylim=(-0.6, 3.6),
        xlabel="Время от первой подсказки, с",
    )
    for ax in axes:
        ax.set_xticks(np.arange(0, 33, 2))
        ax.grid(alpha=0.18)
        ax.set_xlim(0, 32)
    fig.suptitle("Одинаковые кадры   /   Сравнение управления суставами")
    fig.savefig(result / "comparison.png", dpi=140)
    (result / "comparison.json").write_text(encode(report))
    return report


def rerun(source, planar_check=False, control="position"):
    source = Path(source)

    def read(name):
        return json.loads((source / name).read_text())

    o = read("settings.json")
    if o["kin"] or not o["right"] or o["preview"]:
        raise ValueError("Нужна динамическая запись правой руки")
    camera = read("camera.json")
    guided = read("guided.json")
    c = o["config"]
    c["profile"] = Profile(**c["profile"])
    o.update(
        config=Config(**c),
        source=str(source / "frames.jsonl"),
        coeff=read("coefficients.json"),
        record=False,
        size=camera["size"],
        reprocess_points=True,
        control=control,
        planar_check=planar_check,
    )
    result = Path(motion(o, None, lambda: False, lambda: False, None))
    (result / "camera.json").write_text(encode(camera))
    start = guided["first_cue_monotonic"]
    analyze(result, start, guided.get("exercise", "lift"))
    return result, compare(source, result, start, camera["size"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--planar-check",
        action="store_true",
        help="Проверять стабильность длин проекций в плоском опыте",
    )
    parser.add_argument(
        "--control",
        choices=("position", "predict", "offline"),
        default="position",
        help="Управление динамической моделью",
    )
    args = parser.parse_args()
    print(*rerun(args.folder, args.planar_check, args.control))
