import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .calibration import calibrate, correct
from .dsp import Filter, stats
from .electronics import Profile, measure
from .physics import Mount, bench
from .reference import reference
from .sensors import record
from .validation import metrics

AXES = "ax ay az wx wy wz".split()


@dataclass
class Config:
    mode: str = "spring"
    freq: float = 1.0
    amplitude: float = 0.08
    speed: float = 2.0
    force: float = 2.0
    seconds: float = 5.0
    seed: int = 42
    profile: Profile = field(default_factory=Profile)
    cut: float = 25.0
    order: int = 2
    kind: str = "butter"
    window: int = 9
    pos: tuple | None = None
    axis: tuple = (0, 0, 1)
    quat: tuple = (1, 0, 0, 0)


def run(c, coeff=None):
    p = c.profile
    rng = np.random.default_rng(c.seed)
    if coeff is None:
        coeff = calibrate(p, rng)
    pos = (
        c.pos
        if c.pos is not None
        else {"pendulum": (0, 0, -0.5), "spin": (0.15, 0, 0)}.get(c.mode, (0, 0, 0))
    )
    e = bench(
        c.mode,
        mounts=[Mount(pos=pos, quat=c.quat)],
        axis=c.axis,
        freq=c.freq,
        amplitude=c.amplitude,
        speed=c.speed,
        force=c.force,
        dt=1 / p.physics_hz,
    )
    ts, x = record(e, c.seconds)
    m = measure(x, p, np.random.default_rng([c.seed, 1]))
    idx = m.pop("index")
    t = ts[idx]
    ref = reference(
        t, c.mode, c.freq, c.amplitude, c.speed, c.force, pos, c.axis, c.quat
    )
    y = correct(m["raw"], coeff)
    filt = Filter(p.fs, c.cut, c.order, c.kind, c.window).apply(y)
    channels = dict(
        reference=ref,
        physics=x[idx],
        **m,
        calibrated=y,
        filtered=filt,
        error=filt - ref,
    )
    scales = [
        c.amplitude * (2 * np.pi * c.freq) ** 2 if c.mode == "spring" else 9.81
    ] * 3 + [np.sqrt(9.81 / 0.5)] * 3
    report = dict(
        config=asdict(c),
        mount=pos,
        coefficients=coeff,
        external="Внешняя валидация не выполнена",
        metrics={},
        statistics={},
    )
    for key in ("physics", "raw", "calibrated", "filtered"):
        report["metrics"][key] = {
            a: metrics(
                channels[key][:, i], ref[:, i], p.fs, scales[i], 0.1 if i < 3 else 0.01
            )
            for i, a in enumerate(AXES)
        }
        report["statistics"][key] = {
            a: stats(channels[key][:, i], p.fs) for i, a in enumerate(AXES)
        }
    return t, channels, report


def export(path, result):
    from matplotlib.figure import Figure

    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    t, d, r = result
    (path / "report.json").write_text(
        json.dumps(r, ensure_ascii=False, indent=2, allow_nan=False)
    )
    names = ["time_s"]
    cols = [t]
    for k, v in d.items():
        if k == "voltage":
            np.savetxt(
                path / "analog.csv",
                np.column_stack(
                    [
                        np.arange(len(v))
                        / (1040 if r["config"]["profile"]["fs"] == 208 else 1000),
                        v,
                    ]
                ),
                delimiter=",",
                header="time_s," + ",".join(AXES),
                comments="",
            )
            continue
        names.extend(k + "_" + a for a in AXES)
        cols.append(v)
    np.savetxt(
        path / "signals.csv",
        np.column_stack(cols),
        delimiter=",",
        header=",".join(names),
        comments="",
    )
    fig = Figure(figsize=(12, 8), layout="constrained")
    for i, ax in enumerate(fig.subplots(3, 2).flat):
        for k in ("raw", "calibrated", "filtered", "reference"):
            ax.plot(t, d[k][:, i], label=k, lw=1)
        ax.set(xlabel="Время, с", ylabel=AXES[i] + (" · м/с²" if i < 3 else " · рад/с"))
        if i == 0:
            ax.legend()
    fig.savefig(path / "signals.png")


def reopen(path):
    path = Path(path)
    r = json.loads((path / "report.json").read_text())
    a = np.genfromtxt(path / "signals.csv", names=True, delimiter=",")
    d = {
        k[:-3]: np.column_stack([a[k[:-3] + "_" + i] for i in AXES])
        for k in a.dtype.names
        if k.endswith("_ax")
    }
    if (path / "analog.csv").exists():
        d["voltage"] = np.loadtxt(path / "analog.csv", delimiter=",", skiprows=1)[:, 1:]
    return a["time_s"], d, r


if __name__ == "__main__":
    import argparse
    from datetime import datetime

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["spring", "rest", "linear", "spin", "pendulum"],
        default="spring",
    )
    parser.add_argument(
        "--out", default=datetime.now().strftime("runs/%Y%m%d-%H%M%S-%f")
    )
    parser.add_argument("--analog", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run(
        Config(mode=args.mode, seed=args.seed, profile=Profile(analog=args.analog))
    )
    export(args.out, result)
    for k, v in result[2]["metrics"].items():
        print(
            k,
            " ".join(
                f"{a} {m['rmse']:.6g} ({m['accuracy']:.2f}%)"
                if m["accuracy"] is not None
                else f"{a} {m['rmse']:.5g} {'✓' if m['passed'] else '×'}"
                for a, m in v.items()
            ),
        )
    print(args.out, result[2]["external"])
