import subprocess
from html.parser import HTMLParser
from pathlib import Path


class Guide(HTMLParser):
    def __init__(self):
        super().__init__()
        self.destinations = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                self.destinations.append(value)
            if key in {"href", "src"}:
                self.links.append(value)


def test_local_guide_navigation():
    doc = Guide()
    doc.feed(Path("START.html").read_text())
    assert len(set(doc.destinations)) == len(doc.destinations) == 13
    for target in doc.destinations:
        assert "#" + target in doc.links
    for link in doc.links:
        if link.startswith("#"):
            assert link[1:] in doc.destinations
        elif not link.startswith("https://"):
            assert Path(link).is_file()


def test_launch_scripts():
    for script in ("run.sh", "scripts/setup.sh"):
        subprocess.run(["bash", "-n", script], check=True)
