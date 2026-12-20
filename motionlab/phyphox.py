"""Локальный клиент Phyphox REST. Никакого поиска устройств и очистки буферов."""

import csv
import http.client
import ipaddress
import json
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from urllib.parse import urlencode, urlsplit

import numpy as np

UNITS = {"gyroscope": "rad/s", "accelerometer": "m/s2"}
MAX_BYTES = 16 * 1024 * 1024


class Phone:
    def __init__(self, address):
        address = address.strip().translate(str.maketrans("юЮЖж", "..::"))
        url = urlsplit(address if "://" in address else "http://" + address)
        try:
            ip = ipaddress.IPv4Address(url.hostname or "")
            port = url.port if url.port is not None else 80
        except ValueError as exc:
            raise ValueError("Введите адрес с экрана Phyphox, включая порт") from exc
        if (
            url.scheme != "http"
            or url.path not in ("", "/")
            or url.query
            or url.fragment
            or url.username is not None
            or not port
            or not any(
                ip in ipaddress.ip_network(net)
                for net in (
                    "192.168.0.0/16",
                    "10.0.0.0/8",
                    "172.16.0.0/12",
                    "127.0.0.0/8",
                    "169.254.0.0/16",
                )
            )
        ):
            raise ValueError("Ожидается локальный адрес HTTP с IPv4 без пути")
        self.host = str(ip)
        self.port = port

    def get(self, endpoint):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=2.5)
        try:
            conn.request(
                "GET",
                endpoint,
                headers={"Accept": "application/json", "Connection": "close"},
            )
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(
                    f"Phyphox HTTP {response.status} • проверьте удалённый доступ"
                )
            data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError(
                    "Слишком большой буфер. Сохраните данные и откройте новый опыт"
                )
            return json.loads(data)
        except (OSError, http.client.HTTPException) as exc:
            raise ConnectionError(
                f"Нет связи с Phyphox. Проверьте адрес, Wi-Fi и доступ ({exc})"
            ) from exc
        finally:
            conn.close()

    def control(self, cmd):
        if cmd not in ("start", "stop"):
            raise ValueError("Недопустимая команда")
        if self.get("/control?cmd=" + cmd).get("result") is not True:
            raise ValueError("Команда не принята телефоном")


def mapping(config):
    """Имена буферов задаёт эксперимент. Не использовать линейное ускорение без g."""
    result = {}
    for item in config.get("inputs", []):
        kind = item.get("source")
        if kind not in UNITS:
            continue
        names = {k: v for output in item.get("outputs", []) for k, v in output.items()}
        group = [names.get(k) for k in "txyz"]
        if not all(isinstance(v, str) and v for v in group):
            continue
        if kind in result or len(set(group)) != 4:
            raise ValueError("Неоднозначные буферы Phyphox")
        result[kind] = group
    if not result:
        raise ValueError(
            "Откройте «Гироскоп» или «Ускорение с g» с каналами времени и XYZ"
        )
    return result


class Channel:
    def __init__(self, names):
        self.names = names
        self.last = self.first = None
        self.count = self.invalid = self.duplicates = 0
        self.max_gap = 0.0

    def query(self):
        time_name = self.names[0]
        if self.last is None:
            return dict.fromkeys(self.names, "full")
        marker = str(self.last)
        return {
            key: marker if key == time_name else marker + "|" + time_name
            for key in self.names
        }

    def parse(self, buffers, after=None):
        if not all(n in buffers for n in self.names):
            raise ValueError("Изменились каналы. Подключитесь к опыту заново")
        columns = [buffers[n]["buffer"] for n in self.names]
        if len({len(a) for a in columns}) != 1:
            raise ValueError("Разная длина осей Phyphox. Данные не объединены")
        rows = np.array(columns, dtype=float).T
        if rows.ndim != 2 or rows.shape[1] != 4:
            raise ValueError("Неверная форма данных Phyphox")
        valid = np.isfinite(rows).all(axis=1)
        self.invalid += int((~valid).sum())
        rows = rows[valid]
        if not len(rows):
            return rows
        if after is not None:
            rows = rows[rows[:, 0] > after]
            if not len(rows):
                return rows
        diff = np.diff(rows[:, 0])
        if (diff < 0).any() or (self.last is not None and rows[-1, 0] < self.last):
            raise ValueError("Сброс времени Phyphox. Начните отдельную запись")
        fresh = np.r_[True, diff > 0]
        if self.last is not None:
            fresh &= rows[:, 0] > self.last
        self.duplicates += int((~fresh).sum())
        rows = rows[fresh]
        if len(rows):
            if self.first is None:
                self.first = float(rows[0, 0])
            times = np.r_[
                self.last if self.last is not None else self.first, rows[:, 0]
            ]
            self.max_gap = max(self.max_gap, float(np.max(np.diff(times))))
            self.count += len(rows)
            self.last = float(rows[-1, 0])
        return rows

    def stats(self):
        return {
            "samples": self.count,
            "invalid": self.invalid,
            "repeated": self.duplicates,
            "time_s": self.last,
            "max_gap_s": self.max_gap,
            "rate_hz": (self.count - 1) / (self.last - self.first)
            if self.count > 1
            else None,
        }


def receive(phone, root, stop, notify, commands):
    """Одна папка на непрерывный участок. Повторный запуск не сшивает паузу."""
    config = phone.get("/config")
    root = Path(root)
    segment = 1
    while not stop.is_set():
        path = root if segment == 1 else root.with_name(f"{root.name}-{segment:02}")
        _segment(phone, path, stop, notify, commands, config)
        segment += 1


def _segment(phone, root, stop, notify, commands, config):
    channels = {k: Channel(v) for k, v in mapping(config).items()}
    root.mkdir(parents=True, exist_ok=False)
    info = {
        "title": config.get("localTitle") or config.get("title", "Phyphox"),
        "units": {k: UNITS[k] for k in channels},
        "buffers": {k: c.names for k, c in channels.items()},
        "time": "phyphox experiment seconds, excluding pauses",
        "aligned_to_camera": False,
        "source_verified": False,
    }
    meta = root / "phyphox.json"
    meta.write_text(json.dumps(info, ensure_ascii=False, indent=2))
    session = None
    events = []
    first_start = None
    with ExitStack() as stack:
        logs = stack.enter_context((root / "packets.jsonl").open("w"))
        files = {
            k: stack.enter_context((root / (k + ".csv")).open("w", newline=""))
            for k in channels
        }
        writers = {k: csv.writer(f) for k, f in files.items()}
        for w in writers.values():
            w.writerow(["t", "x", "y", "z"])
        try:
            while not stop.is_set():
                cmd = None
                if commands:
                    cmd = commands.popleft()
                    sent = monotonic()
                    phone.control(cmd)
                    logs.write(
                        json.dumps(
                            {"command": cmd, "sent": sent, "received": monotonic()}
                        )
                        + "\n"
                    )
                    logs.flush()
                params = {}
                for channel in channels.values():
                    for key, value in channel.query().items():
                        if key in params and params[key] != value:
                            raise ValueError("Несовместимые общие буферы")
                        params[key] = value
                sent = monotonic()
                reply = phone.get("/get?" + urlencode(params))
                received = monotonic()
                state = reply["status"]
                if session is not None and session != state["session"]:
                    raise ValueError("Смена опыта Phyphox. Начните новую запись")
                session = state["session"]
                current = phone.get("/time")
                if not isinstance(current, list) or current[: len(events)] != events:
                    raise ValueError(
                        "Изменилась шкала времени Phyphox. Подключитесь заново"
                    )
                starts = [e for e in current if e["event"] == "START"]
                if starts and first_start is not None and starts[-1] != first_start:
                    # Следующий запрос заново прочитает полный буфер и отделит новый старт.
                    return
                if starts:
                    first_start = starts[-1]
                events = current
                after = (
                    float(first_start["experimentTime"]) if len(starts) > 1 else None
                )
                block = {
                    k: c.parse(reply["buffer"], after) for k, c in channels.items()
                }
                for key, rows in block.items():
                    writers[key].writerows(rows)
                    files[key].flush()
                stats = {k: c.stats() for k, c in channels.items()}
                packet = {
                    "sent": sent,
                    "received": received,
                    "measuring": state["measuring"],
                    "samples": {k: len(rows) for k, rows in block.items()},
                    "last_s": {k: c.last for k, c in channels.items()},
                }
                logs.write(json.dumps(packet) + "\n")
                logs.flush()
                notify(
                    {
                        "title": info["title"],
                        "root": str(root),
                        "stats": stats,
                        "measuring": state["measuring"],
                        "started": bool(events),
                        "command": cmd,
                        "rtt_ms": (received - sent) * 1000,
                        "rows": {k: v[-1500:].copy() for k, v in block.items()},
                    }
                )
                stop.wait(0.20)
        except Exception as exc:
            info["error"] = str(exc)
            raise
        finally:
            info.update(
                events=events, channels={k: c.stats() for k, c in channels.items()}
            )
            meta.write_text(
                json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False)
            )
