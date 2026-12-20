"""Журнал одним HTML-файлом для просмотра отдельно от архива проекта."""

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def embedded(path):
    kind = "svg+xml" if path.suffix == ".svg" else "png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{kind};base64,{data}"


def build():
    text = (ROOT / "START.html").read_text()
    extra = []
    assets = [
        *sorted((ROOT / "guide").glob("*.png")),
        ROOT / "chessboard.svg",
        ROOT / "benchmarks/drive_control.png",
    ]
    for path in assets:
        name = path.relative_to(ROOT).as_posix()
        anchor = f"fig-{path.stem}"
        text = text.replace(f'href="{name}"', f'href="#{anchor}" id="link-{anchor}"')
        src = embedded(path)
        if path.parent.name == "guide":
            text = text.replace(f'src="{name}"', f'src="{src}"')
        extra.append(
            f'<a href="#link-{anchor}" class="zoom" id="{anchor}" aria-label="Закрыть изображение"><img src="{src}" alt="{path.stem}"></a>'
        )
    text = text.replace("</main>", "</main>" + "".join(extra))
    return text.replace(
        "</style>",
        """
    .zoom {display:none}
    @media screen {
    .zoom:target {display:flex;position:fixed;inset:0;background:#112236f5;z-index:5;cursor:zoom-out}
    .zoom img {width:100%;height:100%;object-fit:contain}
    .zoom::before {content:"×";background:#112236;color:white;border-radius:20px;position:absolute;top:12px;right:12px;padding:0 10px;font-size:25px}
    }
    </style>""",
    )


if __name__ == "__main__":
    out = ROOT / "dist" / "MotionLab-Journal.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(build())
    print(out)
    manual = out.with_name("MotionLab-Handbook.html")
    manual.write_bytes((ROOT / "HANDBOOK.html").read_bytes())
    print(manual)
