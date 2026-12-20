"""Запись движения и воспроизведение. Протокол кадров отделён от шкалы 1 кГц."""

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

import cv2 as cv
import mujoco as mj
import numpy as np

from .android import DIRECT, ScrcpySource
from .arm import PARTS, exercise
from .calibration import calibrate, correct
from .camera import AndroidUsbCameraSource, Recorder, VideoFileSource
from .control import offline_plan
from .dsp import Filter
from .electronics import Stream
from .experiments import AXES
from .retarget import Replay, Tracker, joint_targets
from .vision import Pose, intrinsics, overlay


def folder():
    return Path(datetime.now().strftime("runs/%Y%m%d-%H%M%S-%f"))


def encode(x):
    return json.dumps(
        x, default=lambda v: v.tolist(), ensure_ascii=False, allow_nan=False
    )


class ArmMeasurement:
    def __init__(self, root, c, coeff, stack):
        if coeff is None:
            coeff = calibrate(c.profile, np.random.default_rng(c.seed))
        self.coeff = coeff
        (root / "coefficients.json").write_text(encode(coeff))
        self.sensors = []
        self.electronics = []
        self.voltage = []
        self.clips = np.zeros((3, 6), dtype=int)
        self.root = root
        self.profile = c.profile
        self.hz = c.profile.physics_hz
        self.last = None
        self.count = 0
        for j, b in enumerate(PARTS):
            sensor = Stream(c.profile, [c.seed, j + 1])
            filt = Filter(c.profile.fs, c.cut, c.order, c.kind, c.window)
            writer = csv.writer(stack.enter_context((root / (b + ".csv")).open("w")))
            writer.writerow(
                ["time_s"]
                + [k + "_" + v for k in ("raw", "calibrated", "filtered") for v in AXES]
            )
            self.sensors.append((sensor, filt, writer))
            if not c.profile.ideal:
                codes = csv.writer(
                    stack.enter_context((root / (b + "_adc.csv")).open("w"))
                )
                keys = ["code", "quant_V"] if c.profile.analog else ["code"]
                codes.writerow(
                    ["time_s"] + [k + "_" + axis for k in keys for axis in AXES]
                )
                self.electronics.append(codes)
                if c.profile.analog:
                    voltage = csv.writer(
                        stack.enter_context((root / (b + "_voltage.csv")).open("w"))
                    )
                    voltage.writerow(["time_s"] + ["V_" + axis for axis in AXES])
                    self.voltage.append(voltage)

    def finish(self):
        if not self.profile.ideal:
            (self.root / "clipping.json").write_text(
                encode(
                    dict(
                        hz=self.hz,
                        samples=self.sensors[0][0].count,
                        before_rc=dict(zip(PARTS, self.clips, strict=True)),
                    )
                )
            )

    def apply(self, rows):
        a = np.array(rows)
        if self.hz != 1000:
            if self.last is not None:
                a = np.vstack([self.last, a])
            self.last = a[-1].copy()
            end = int(np.floor(a[-1, 0] * self.hz + 1e-8)) + 1
            t = np.arange(self.count, end) / self.hz
            self.count = end
            a = np.column_stack([t, *[np.interp(t, a[:, 0], v) for v in a[:, 1:].T]])
        output = []
        for j, (sensor, filt, writer) in enumerate(self.sensors):
            m = sensor.apply(a[:, 1 + 6 * j : 7 + 6 * j])
            if self.electronics:
                self.clips[j] += sensor.clipped.sum(0)
                if self.voltage:
                    self.voltage[j].writerows(np.column_stack([a[:, 0], m["voltage"]]))
                cols = [a[m["index"], 0], m["code"]]
                if self.voltage:
                    cols.append(m["quant_V"])
                self.electronics[j].writerows(np.column_stack(cols))
            if not len(m["index"]):
                continue
            y = correct(m["raw"], self.coeff)
            z = filt.apply(y)
            data = np.column_stack([m["raw"], y, z])
            t = a[m["index"], 0]
            writer.writerows(np.column_stack([t, data]))
            output.append(data)
        return np.column_stack([t, *output]) if output else np.empty((0, 55))


def angle_tracker(options):
    return Tracker(
        options["right"],
        tau=0.035 if options.get("control", "position") == "position" else 0.0,
        lengths=options["lengths"],
        planar_check=options.get("planar_check", False),
    )


def plan_recording(options, stop):
    """Отдельный проход по точкам или командам. Видеоустройства здесь недоступны."""
    tr = angle_tracker(options)
    times = []
    angles = []
    with open(options["source"]) as stream:
        for row in map(json.loads, stream):
            if stop():
                raise InterruptedError("Расчёт остановлен")
            times.append(row["time"])
            angles.append(
                tr.update_joints(row["points"], options["size"], row["time"])
                if options.get("reprocess_points")
                else joint_targets(row)
            )
    return offline_plan(times, angles)


def motion(o, send, stop, pause, shot):
    from contextlib import ExitStack

    control = o.get("control", "position")
    if control == "offline" and not o["source"].endswith(".jsonl"):
        raise ValueError("Офлайн-управление требует frames.jsonl с углами")
    if control != "position" and (o["kin"] or o["preview"]):
        raise ValueError("Управление моментами требует динамического режима")
    plan = plan_recording(o, stop) if control == "offline" else None
    from .arm_results import PROTOCOL

    o = dict(o, analysis_protocol=PROTOCOL)
    root = folder()
    root.mkdir(parents=True)
    (root / "settings.json").write_text(
        encode({k: asdict(v) if k == "config" else v for k, v in o.items()})
    )
    mode = o["source"]
    offline = bool(o.get("reprocess_points"))
    if offline and (not mode.endswith(".jsonl") or o["preview"]):
        raise ValueError("Для пересчёта нужна запись ключевых точек")
    live = mode == DIRECT or mode.startswith("/dev/video")
    preview = o["preview"]
    batch = mode == "exercise" and send is None
    from .physics import Mount
    from .validation import tracking

    mounts = None
    if o.get("mounts"):
        mounts = [
            Mount(name=b, body=b, pos=pos, quat=q)
            for b, (pos, q) in zip(PARTS, o["mounts"], strict=True)
        ]
    replay = Replay(o["kin"], o["lengths"], mounts, control=control, plan=plan)
    tracker = angle_tracker(o)
    n = 0
    prev = None
    avg = None
    with ExitStack() as stack:
        src = pose = writer = rows = render = None
        log = stack.enter_context((root / "frames.jsonl").open("w"))
        if not o["kin"] and not preview:
            pipeline = ArmMeasurement(root, o["config"], o["coeff"], stack)
            rows = csv.writer(stack.enter_context((root / "ideal.csv").open("w")))
            rows.writerow(["time_s"] + [b + "_" + v for b in PARTS for v in AXES])
        if not preview and not offline and not batch:
            render = stack.enter_context(mj.Renderer(replay.e.m, height=360, width=480))
        if mode.endswith(".jsonl"):
            lines = iter(stack.enter_context(open(mode)))
        elif mode != "exercise":
            if not preview:
                pose = Pose()
                stack.callback(pose.close)
            if mode == DIRECT:
                src = ScrcpySource(size=tuple(o["size"]), fps=o["fps"])
            elif live:
                src = AndroidUsbCameraSource(mode, size=tuple(o["size"]), fps=o["fps"])
            else:
                src = VideoFileSource(mode)
            stack.callback(src.close)
            (root / "camera.json").write_text(encode(src.params))
        while not stop():
            if pause() and not live:
                sleep(0.04)
                continue
            start = monotonic()
            im = p = None
            info = ""
            if src:
                frame = src.read()
                if frame is None:
                    break
                t = frame.time
                if live and not frame.params["requested_supported"]:
                    info = "Запрошенный режим не подтверждён • "
                info += f"{frame.size[0]}×{frame.size[1]} · пропуски ≈{src.drops}"
                if o["record"]:
                    if not writer:
                        writer = Recorder(
                            root / "source.avi", src.fps or o["fps"], frame.size
                        )
                        stack.callback(writer.close)
                    writer.add(frame)
                im = frame.image.copy() if o.get("rotate") else frame.image
                if shot():
                    cv.imwrite(str(root / f"board-{n}.png"), im)
                if o["camera_cal"]:
                    if n == 0:
                        k, d = intrinsics(o["camera_cal"], frame)
                    im = cv.undistort(im, k, d)
                if o.get("rotate"):
                    im = cv.rotate(im, cv.ROTATE_180)
                if not preview:
                    p = pose.detect(im, t)
                    q = tracker.update_joints(p, frame.size, t)
                    overlay(im, p)
            elif mode == "exercise":
                t = n / 30
                if t >= o["config"].seconds:
                    break
                q = exercise(t, o["exercise"])
            else:
                line = next(lines, None)
                if not line:
                    break
                saved = json.loads(line)
                t = saved["time"]
                if offline:
                    p = saved["points"]
                    q = tracker.update_joints(p, o["size"], t)
                else:
                    q = joint_targets(saved)
                    tracker.reason = saved.get("missing_reason")
                    tracker.warning = saved.get("projection_warning")
                    tracker.rejected = saved.get("rejected_segments", [])
            if prev is not None and t > prev:
                avg = (t - prev) if avg is None else 0.9 * avg + 0.1 * (t - prev)
            prev = t
            scene = None
            data = dict(time=t)
            samples = []
            if not preview:
                data, samples = replay.advance(t, q)
                if rows and samples:
                    rows.writerows(samples)
                    samples = pipeline.apply(samples)
                if render is not None:
                    render.update_scene(replay.e.d, camera="front")
                    scene = render.render()
                if data["target"] is not None:
                    info += f" · Δ кисти {data['tip_error'] * 100:.1f} см"
                else:
                    names = ("плечо", "локоть", "кисть")
                    missing = ", ".join(
                        name
                        for name, ok in zip(names, data["observed"], strict=True)
                        if not ok
                    )
                    info += " · Удержание: " + missing
                    if tracker.reason:
                        info += " · " + tracker.reason
                if tracker.warning:
                    info += " · " + tracker.warning
            now = monotonic()
            data.update(
                points=p,
                missing_reason=tracker.reason,
                projection_warning=tracker.warning,
                rejected_segments=tracker.rejected,
                received=frame.received if src else start,
                processed=now,
                index=n,
            )
            if offline:
                # Только метки исходной съёмки имеют общую шкалу с подсказками.
                data.update(
                    received=saved["received"],
                    processed=saved["processed"],
                    reprocess_s=now - start,
                )
                log.write(encode(data) + "\n")
                n += 1
                continue
            if n == 0:
                first_received = data["received"]
            data["throughput"] = n / max(data["received"] - first_received, 1e-6)
            log.write(encode(data) + "\n")
            fps = 1 / avg if avg else 0
            status = f"{root.name}  ·  {fps:.1f} кадр/с по меткам  ·  {(now - data['received']) * 1000:.0f} мс  {info}"
            if live:
                status += f" · обработано {data['throughput']:.1f} кадр/с"
            if not batch:
                send((im, scene, data, np.asarray(samples), status))
            n += 1
            if not live and not batch:
                sleep(max(0, min(avg or 1 / 30, 0.2) - (monotonic() - start)))
    if not preview and not o["kin"]:
        pipeline.finish()
        with (root / "frames.jsonl").open() as f:
            entries = []
            for line in f:
                a = json.loads(line)
                entries.append(
                    {
                        k: a[k]
                        for k in (
                            "time",
                            "actual",
                            "target",
                            "angle_error",
                            "joint_error",
                            "tip_error",
                        )
                    }
                )
        (root / "tracking.json").write_text(encode(tracking(entries)))
    return str(root)
