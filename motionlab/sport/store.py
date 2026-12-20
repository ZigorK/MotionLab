"""Хранилище отдельных документов. Исходные видео принадлежат пользователю."""

import json
import os
import re
from pathlib import Path
from uuid import uuid4


def base():
    home = os.environ.get("MOTIONLAB_HOME")
    default = Path(
        os.environ.get("LOCALAPPDATA")
        or os.environ.get("XDG_DATA_HOME")
        or Path.home() / ".local/share"
    )
    return Path(home) if home else default / "MotionLab"


class Store:
    def __init__(self, path=None):
        self.home = Path(path or base())
        self.home.mkdir(mode=0o700, parents=True, exist_ok=True)

    def path(self, group, key):
        if group not in (
            "profiles",
            "history",
            "references",
            "settings",
            "media",
            "tracks",
        ) or not re.fullmatch("[a-f0-9]{32}|prefs", key):
            raise ValueError("Неверное имя записи")
        p = self.home / group
        p.mkdir(mode=0o700, exist_ok=True)
        if group == "tracks":
            return p / (key + ".npz")
        return p / (key + (".mkv" if group == "media" else ".json"))

    def put(self, group, item, key=None):
        key = key or uuid4().hex
        path = self.path(group, key)
        data = json.dumps(dict(item, id=key), ensure_ascii=False, allow_nan=False)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(path)
        return key

    def get(self, group, key):
        return json.loads(self.path(group, key).read_text(encoding="utf-8"))

    def items(self, group):
        rows = []
        for path in self.path(group, "prefs").parent.glob("*.json"):
            try:
                entry = self.get(group, path.stem)
                if isinstance(entry, dict) and entry.get("id") == path.stem:
                    rows.append(entry)
            except (OSError, ValueError):
                continue
        return sorted(rows, key=lambda x: x.get("date", ""), reverse=True)

    def remove(self, group, key):
        if group in ("history", "references"):
            self.path("tracks", key).unlink(missing_ok=True)
        if group == "history":
            self.path("media", key).unlink(missing_ok=True)
        self.path(group, key).unlink()
