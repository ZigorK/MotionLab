"""Подсказки берутся из того же файла, который открывает F1."""

from html.parser import HTMLParser
from pathlib import Path

HANDBOOK = Path(__file__).resolve().parents[1] / "HANDBOOK.html"


class Handbook(HTMLParser):
    def __init__(self):
        super().__init__()
        self.entries = {}
        self.name = ""
        self.text = ""

    def handle_starttag(self, tag, attrs):
        if tag in ("dt", "dd"):
            self.text = ""

    def handle_data(self, data):
        self.text += data

    def handle_endtag(self, tag):
        if tag == "dt":
            self.name = self.text.strip()
        elif tag == "dd":
            self.entries.setdefault(self.name, []).append(self.text.strip())


def hints():
    doc = Handbook()
    if HANDBOOK.is_file():
        doc.feed(HANDBOOK.read_text(encoding="utf-8"))
    return doc.entries
