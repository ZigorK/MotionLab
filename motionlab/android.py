"""Прямой USB для scrcpy 5.0.1. Метки PTS в мкс, только камера, без управления."""

import secrets
import shutil
import socket
import struct
import subprocess
from contextlib import suppress
from pathlib import Path
from time import monotonic, sleep

from .camera import Frame

DIRECT = "Android USB · scrcpy"
ADB = ["adb", "-d"]


def adb(*args):
    try:
        return subprocess.check_output(
            [*ADB, *args], text=True, timeout=8, stderr=subprocess.STDOUT
        ).strip()
    except subprocess.CalledProcessError as e:
        raise OSError("ADB USB: " + e.output.strip()) from e


def receive(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise OSError(
                "Поток Android прерван. Проверьте соединение и доступ к камере"
            )
        data.extend(chunk)
    return bytes(data)


def header(raw):
    a, b, c = struct.unpack(">III", raw)
    if a >> 31:
        return "session", b, c
    if not 0 < c <= 32 * 1024 * 1024:
        raise ValueError("Повреждён заголовок scrcpy")
    return ("config" if a & (1 << 30) else "frame"), ((a & 0x1FFFFFFF) << 32) | b, c


class ScrcpySource:
    live = True

    def __init__(self, size=(1280, 720), fps=30, *, high_speed=False, camera_id=None):
        import av

        self.av = av
        self.decoder = av.CodecContext.create("h264", "r")
        self.decoder.thread_count = 1
        self.port = self.sock = self.proc = self.jar = None
        self.last = None
        self.drops = self.index = 0
        self.fps = fps
        self.size = tuple(size)
        self.state = "подключение"
        self.config = b""
        exe = shutil.which("scrcpy")
        if not exe:
            raise OSError("Не найден scrcpy")
        version = subprocess.check_output(
            [exe, "--version"], text=True, timeout=5
        ).split()[1]
        if version != "5.0.1":
            raise OSError(
                "Прямой источник проверен с scrcpy 5.0.1. Используйте V4L2 или эту версию"
            )
        server = next(
            (
                p
                for p in (
                    Path(exe).resolve().with_name("scrcpy-server"),
                    Path("/usr/share/scrcpy/scrcpy-server"),
                    Path("/usr/local/share/scrcpy/scrcpy-server"),
                )
                if p.is_file()
            ),
            None,
        )
        if not server:
            raise OSError("Не найден scrcpy-server")
        if not (1 <= fps <= 480 and all(16 <= v <= 8192 for v in self.size)):
            raise ValueError("Неизвестный видеорежим")
        if camera_id is not None and not str(camera_id).isdecimal():
            raise ValueError("Неверный номер камеры Android")
        adb("get-state")
        scid = f"{secrets.randbits(31):08x}"
        self.jar = f"/data/local/tmp/motionlab-{scid}.jar"
        self.params = dict(
            source=DIRECT,
            model=adb("shell", "getprop", "ro.product.model"),
            nominal=fps,
            size=self.size,
            requested_supported=None,
            high_speed=high_speed,
            timebase="MediaCodec PTS",
        )
        try:
            adb("push", str(server), self.jar)
            self.port = int(adb("forward", "tcp:0", f"localabstract:scrcpy_{scid}"))
            self.proc = subprocess.Popen(
                [
                    *ADB,
                    "shell",
                    "CLASSPATH=" + self.jar,
                    "app_process",
                    "/",
                    "com.genymobile.scrcpy.Server",
                    version,
                    f"scid={scid}",
                    "log_level=warn",
                    "tunnel_forward=true",
                    "control=false",
                    "audio=false",
                    "cleanup=false",
                    "send_device_meta=false",
                    "video_source=camera",
                    "camera_facing=back" if camera_id is None else f"camera_id={camera_id}",
                    *(["camera_high_speed=true"] if high_speed else []),
                    f"camera_size={size[0]}x{size[1]}",
                    f"camera_fps={fps}",
                ],
                stdout=subprocess.DEVNULL,
            )
            deadline = monotonic() + 7
            while self.proc.poll() is None and monotonic() < deadline:
                self.sock = socket.create_connection(
                    ("127.0.0.1", self.port), timeout=4
                )
                if self.sock.recv(1) == b"\0":
                    break
                self.sock.close()
                sleep(0.08)
            else:
                raise OSError(
                    "Нет ответа scrcpy. Проверьте телефон и разрешение камеры"
                )
            if receive(self.sock, 4) != b"h264":
                raise OSError(
                    "Не удалось открыть камеру. Проверьте разрешение и частоту"
                )
            self.state = "открыт"
        except BaseException:
            self.close()
            raise

    def read(self):
        while True:
            kind, value, length = header(receive(self.sock, 12))
            if kind == "session":
                if (value, length) != self.size:
                    raise OSError(f"Камера выдала {value}×{length}, измените режим")
                continue
            data = receive(self.sock, length)
            if kind == "config":
                self.config = data
                continue
            received = monotonic()
            packet = self.av.Packet(self.config + data)
            self.config = b""
            packet.pts = value
            decoded = self.decoder.decode(packet)
            if not decoded:
                continue
            img = decoded[0]
            t = img.pts / 1e6
            if self.last is not None:
                if t <= self.last:
                    raise ValueError("Нарушена последовательность PTS")
                self.drops += max(0, round((t - self.last) * self.fps) - 1)
            self.last = t
            self.state = "поток"
            frame = Frame(
                img.to_ndarray(format="bgr24"), t, self.index, self.params, received
            )
            self.index += 1
            return frame

    def close(self):
        if self.sock:
            self.sock.close()
        if self.proc:
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=3)
        if self.port:
            with suppress(OSError, subprocess.TimeoutExpired):
                adb("forward", "--remove", f"tcp:{self.port}")
            self.port = None
        if self.jar:
            with suppress(OSError, subprocess.TimeoutExpired):
                adb("shell", "rm", self.jar)
            self.jar = None
        self.state = "закрыт"
