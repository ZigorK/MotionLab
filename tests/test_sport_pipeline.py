import threading
from time import monotonic, sleep

import numpy as np
import pytest

from motionlab.camera import Frame
from motionlab.sport.catalog import builtin
from motionlab.sport.live import Live, Writer
from motionlab.sport.motion import standard
from motionlab.sport.people import Athlete
from motionlab.sport.pipeline import analyze, reference, scan
from motionlab.sport.quality import (
    BLUR,
    BRIGHT,
    CROP,
    DARK,
    POINT,
    frequency,
    image_quality,
    pose_quality,
)
from motionlab.sport.video import frames, inspect


def fixture(n):
    t, p, people, _ = builtin("jacks", n)
    p = p[::4].copy()
    p[..., :2] *= 0.21
    p[..., 1] += 485
    if n == 1:
        p[..., 0] += 463
    else:
        p[..., 0] += 490
    return p, people


class FakePose:
    def __init__(self, p):
        self.p = p

    def detect_all(self, im, t):
        return list(self.p[min(len(self.p) - 1, round(t * 30))].copy())

    def close(self):
        pass


def test_quality():
    def blank(x):
        return np.full((480, 640, 3), x, np.uint8)

    for x, label in [(0, DARK), (255, BRIGHT), (123, BLUR)]:
        assert label in image_quality(blank(x))[0]
    p, a = fixture(1)
    q = p[0, 0].copy()
    q[11, 0] = -1
    assert pose_quality("jacks", a[0], q, (960, 540)) == CROP
    q[11, 3] = 0
    assert pose_quality("jacks", a[0], q, (960, 540)) == POINT
    assert not frequency("jab", 20)[0]


@pytest.mark.parametrize("n", [1, 2])
def test_record_scan_compare(tmp_path, n):
    p, people = fixture(n)
    path = tmp_path / "capture.mkv"
    im = np.random.default_rng(42).integers(0, 255, (540, 960, 3), dtype=np.uint8)
    for i in range(len(p)):
        f = Frame(im, i / 30, i, {}, monotonic())
        if not i:
            writer = Writer(path, f, 30)
        writer.write(f)
    writer.close()
    cap = scan(inspect(path), "jacks", people, model=FakePose(p))
    ref = reference(cap, "jacks", people, "Эталон")
    assert len(analyze(cap, "jacks", people, standard("jacks", n))["people"]) == n
    result = analyze(cap, "jacks", people, ref)
    assert min(result["scores"]) > 85
    assert all(len(seq) == 2 for seq in result["people"])
    assert len(result["sync"]) == 2 * (n - 1)


@pytest.mark.parametrize("n", [1, 2])
def test_live_queues(tmp_path, n):
    p, people = fixture(n)
    im = np.random.default_rng(21).integers(0, 255, (540, 960, 3), dtype=np.uint8)

    class Stream:
        i = 0
        closed = False

        def read(self):
            if self.i >= len(p):
                return None
            sleep(0.014)
            f = Frame(im, self.i / 30, self.i, {}, monotonic())
            self.i += 1
            return f

        def close(self):
            self.closed = True

    src = Stream()
    live = Live(
        lambda: src, tmp_path / "f.mkv", 30, "jacks", people, standard("jacks", n)
    )
    th = threading.Thread(target=live.run, args=(FakePose(p),))
    th.start()
    while not live.ready and th.is_alive():
        sleep(0.005)
    live.start()
    th.join(8)
    assert not th.is_alive() and src.closed and not live.error
    assert live.stats["written"] > 20 and len(live.output) == 1
    assert len(list(frames(inspect(live.path)))) == live.stats["written"]


def test_quality_angle_and_shake():
    from motionlab.sport.quality import SHAKE, VIEW

    p, a = fixture(1)
    q = p[0, 0].copy()
    q[12, :2] = q[11, :2] + 1
    q[24, :2] = q[23, :2] + 1
    assert pose_quality("jacks", a[0], q, (960, 540)).startswith(VIEW)
    im = np.random.default_rng(42).integers(0, 255, (288, 512, 3), dtype=np.uint8)
    prev = image_quality(im)[-1]
    assert SHAKE in image_quality(np.roll(im, 12, axis=1), prev)[0]


def test_profile_ratios_and_pose_failures():
    from motionlab.sport.motion import features

    p, _ = fixture(1)
    u = p[:, 0]
    assert not np.allclose(
        features("jacks", u, Athlete(leg=85, width=40))[:, 1],
        features("jacks", u, Athlete())[:, 1],
    )
    _, p, *_ = builtin("jab", 1)
    assert not np.allclose(
        features("jab", p[:, 0], Athlete(upper=40, forearm=23))[:, 1],
        features("jab", p[:, 0], Athlete())[:, 1],
    )


def test_rejected_frame_preserves_observed_confidence(tmp_path):
    p, athletes = fixture(1)
    path = tmp_path / "night.mkv"
    im = np.zeros((540, 960, 3), np.uint8)
    for i in range(10):
        frame = Frame(im, i / 30, i, {}, monotonic())
        if i == 0:
            writer = Writer(path, frame, 30)
        writer.write(frame)
    writer.close()
    cap = scan(inspect(path), "jacks", athletes, model=FakePose(p))
    assert not cap.quality["ok"]
    cap.save(tmp_path / "x.npz")
    with np.load(tmp_path / "x.npz") as x:
        assert x["observed_confidence"][1, 0, 11] == 1
        assert x["poses"][1, 0, 11, 3] == 0
    with pytest.raises(ValueError, match="Недостаточно"):
        analyze(cap, "jacks", athletes, standard("jacks", 1))
