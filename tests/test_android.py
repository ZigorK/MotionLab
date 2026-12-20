import socket
import struct
import pytest
import numpy as np
from motionlab.android import header, receive, ScrcpySource


def test_packet_fields():
    assert header(struct.pack(">III", 1 << 31, 1280, 720)) == ("session", 1280, 720)
    assert header(struct.pack(">QI", 1 << 62, 120)) == ("config", 0, 120)
    assert header(struct.pack(">QI", (1 << 61) + 96000000000, 15000)) == (
        "frame",
        96000000000,
        15000,
    )
    with pytest.raises(ValueError):
        header(struct.pack(">QI", 0, 2**32 - 1))


def test_disconnected_stream():
    a, b = socket.socketpair()
    with a, b:
        a.sendall(b"a")
        a.shutdown(socket.SHUT_WR)
        with pytest.raises(OSError):
            receive(b, 12)


def test_usb_clock_and_gaps():
    import av

    s = ScrcpySource.__new__(ScrcpySource)
    s.av = av
    s.size = (16, 16)
    s.config = b""
    s.index = s.drops = 0
    s.fps = 30
    s.last = None
    s.params = {}

    class Decoder:
        def decode(self, packet):
            img = av.VideoFrame.from_ndarray(
                np.zeros((16, 16, 3), np.uint8), format="bgr24"
            )
            img.pts = packet.pts
            return [img]

    s.decoder = Decoder()
    a, b = socket.socketpair()
    with a, b:
        s.sock = b
        a.sendall(struct.pack(">III", 1 << 31, 16, 16))
        for pts in [1000000, 1066667]:
            a.sendall(struct.pack(">QI", pts, 1) + b"f")
        assert s.read().time == 1
        assert s.read().time == pytest.approx(1.066667)
        assert s.drops == 1


def test_cues():
    from motionlab.guided import cue

    assert "начало" in cue(6.99)
    for i in range(4):
        t = 7 + 8 * i
        assert "Поднимай" in cue(t) and "Держи" in cue(t + 3)
        assert "опускай" in cue(t + 4) and "внизу" in cue(t + 7)
    assert "Готово" in cue(39)
