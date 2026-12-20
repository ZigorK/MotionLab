from fractions import Fraction

import av
import numpy as np
import pytest

from motionlab.sport.devices import Mode, android_modes, uvc_modes
from motionlab.sport.video import frames, inspect, snapshot


def video(path, pts, rate=120, codec="libx264", rotation=0):
    with av.open(str(path), "w") as out:
        s = out.add_stream(codec, rate=rate)
        if rotation:
            s.set_display_rotation(rotation)
        if codec == "libx265":
            s.cctx.options = {"x265-params": "log-level=error:pools=1"}
        s.cctx.width, s.cctx.height = 160, 96
        s.cctx.pix_fmt = "yuv420p"
        for p in pts:
            f = av.VideoFrame.from_ndarray(
                np.full((96, 160, 3), p % 255, np.uint8), format="bgr24"
            )
            f.pts = p
            f.time_base = Fraction(1, rate)
            out.mux(s.encode(f))
        out.mux(s.encode())


def test_vfr_and_hfr(tmp_path):
    p = tmp_path / "v.mp4"
    video(p, [0, 1, 2, 4, 6, 9, 10])
    c = inspect(p)
    assert c.variable
    assert [f.time for f in frames(c)] == pytest.approx(
        np.array([0, 1, 2, 4, 6, 9, 10]) / 120
    )
    assert snapshot(c, 4 / 120).time == pytest.approx(4 / 120)
    video(p, range(120), 240)
    assert len(list(frames(inspect(p)))) == 120
    p.write_bytes(b"bad")
    with pytest.raises(ValueError):
        inspect(p)


def test_device_modes():
    assert uvc_modes(
        "[0]: 'MJPG'\nSize: Discrete 1280x720\nInterval: Discrete 0.008s (120.000 fps)"
    ) == [Mode((1280, 720), 120, False, "MJPG")]
    a = android_modes(
        "--camera-id=0    (back, 4000x3000, fps={15, 30, 60})\n - 1920x1080\n High speed capture (--camera-high-speed):\n - 1280x720 (fps={120, 240})\n --camera-id=1 (front, 640x480)"
    )
    assert (
        list(a) == ["0"]
        and a["0"][0].fps == 60
        and Mode((1280, 720), 240, True) in a["0"]
    )


@pytest.mark.parametrize(
    "ext,encoder,codec",
    [
        ("mov", "libx264", "h264"),
        ("mp4", "libx265", "hevc"),
        ("avi", "mpeg4", "mpeg4"),
        ("mkv", "libx264", "h264"),
        ("webm", "libvpx-vp9", "vp9"),
    ],
)
def test_container_decoding(tmp_path, ext, encoder, codec):
    path = tmp_path / ("пример." + ext)
    video(path, range(16), 60, encoder)
    clip = inspect(path)
    assert clip.codec == codec and (clip.width, clip.height) == (160, 96)
    timeline = [f.time for f in frames(clip)]
    assert len(timeline) == 16 and timeline[-1] == pytest.approx(0.25, abs=0.001)


def test_rotation_metadata(tmp_path):
    p = tmp_path / "rotated.mp4"
    video(p, range(24), 30, rotation=90)
    clip = inspect(p)
    assert (clip.width, clip.height) == (96, 160)
    assert snapshot(clip).size == (96, 160)


def test_player_reverse_one_frame_vfr(tmp_path):
    from motionlab.studio.player import Track

    p = tmp_path / "vfr.mp4"
    video(p, [0, 1, 3, 5, 6, 8, 11, 12])
    track = Track(inspect(p))
    images = list(frames(track.src))
    for k in (3, 4, 3, 2, 1, 3, 6, 7, 0):
        assert np.array_equal(track.at(images[k].time, False), images[k].image)
    track.iterator.close()


def test_recommended_mode_depends_on_exercise():
    from motionlab.sport.devices import ordered
    from motionlab.sport.catalog import CATALOG

    modes = [
        Mode((1920, 1080), 60),
        Mode((1280, 720), 120, True),
        Mode((320, 240), 120),
    ]
    assert ordered(modes, CATALOG["jab"].recommend)[0] == modes[1]
    assert ordered(modes, CATALOG["jacks"].recommend)[0] == modes[0]
