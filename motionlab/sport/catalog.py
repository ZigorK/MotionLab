import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import ROOT
from .people import Athlete


@dataclass(frozen=True)
class Exercise:
    sport: str
    name: str
    view: str
    min_fps: int
    recommend: int
    points: tuple
    phases: tuple
    counts: tuple
    features: tuple
    # (параметр, единица, полуширина допуска, вес)


BOX = (
    ("Угол локтя", "°", 15, 0.32),
    ("Вылет руки", "%", 10, 0.18),
    ("Наклон корпуса", "°", 10, 0.14),
    ("Высота второй кисти", "% корпуса", 16, 0.12),
    ("Время выноса", "с", 0.09, 0.12),
    ("Время возврата", "с", 0.10, 0.12),
)


def straight(name):
    return Exercise(
        "Бокс",
        name,
        "Сбоку, рабочая рука ближе к камере. Движение параллельно экрану. Видны обе кисти и таз.",
        30,
        120,
        (11, 12, 15, 16, 23, 24),
        ("Вынос", "Разгибание", "Возврат"),
        (1,),
        BOX,
    )


CALISTHENICS = {
    "pushup": Exercise(
        "Калистеника",
        "Отжимания от пола",
        "Сбоку с 2–3 м, объектив на уровне корпуса в упоре. Осветите ближнюю сторону. "
        "Покажите кисти, локти, плечи, таз, колени и стопы. Начните и закончите в упоре на прямых руках.",
        15,
        60,
        (11, 12, 23, 24),
        ("Опускание", "Нижняя точка", "Подъём"),
        (1, 2),
        (
            ("Опускание плеч", "% руки", 14, 0.24),
            ("Сгибание рук", "°", 18, 0.16),
            ("Линия таза", "% корпуса", 9, 0.18),
            ("Наклон в упоре", "°", 10, 0.09),
            ("Разгибание рук", "°", 14, 0.09),
            ("Время опускания", "с", 0.22, 0.12),
            ("Время подъёма", "с", 0.22, 0.12),
        ),
    ),
    "pullup": Exercise(
        "Калистеника",
        "Подтягивания на перекладине",
        "Спереди с 3–5 м, камера горизонтально на уровне груди. Ровный свет спереди. "
        "Оставьте в кадре перекладину, обе руки, таз, колени и стопы. Начните и закончите в спокойном висе.",
        20,
        60,
        (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28),
        ("Подъём", "Верхняя точка", "Спуск"),
        (1, 2),
        (
            ("Высота подъёма", "% руки", 15, 0.24),
            ("Сгибание рук", "°", 25, 0.13),
            ("Боковой наклон", "°", 9, 0.08),
            ("Раскачивание", "% корпуса", 16, 0.12),
            ("Движение ног", "% корпуса", 19, 0.10),
            ("Разгибание рук", "°", 14, 0.09),
            ("Время подъёма", "с", 0.33, 0.12),
            ("Время спуска", "с", 0.33, 0.12),
        ),
    ),
}

CATALOG = {
    "jab": straight("Джеб · передняя рука"),
    "cross": straight("Кросс · задняя рука"),
    "jacks": Exercise(
        "Фитнес",
        "Прыжки «звезда»",
        "Спереди, человек целиком. В паре стойте рядом без перекрытий.",
        20,
        60,
        (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28),
        ("Раскрытие", "Верхняя точка", "Возврат"),
        (1, 2),
        (
            ("Подъём рук", "°", 16, 0.29),
            ("Разведение ног", "°", 12, 0.22),
            ("Асимметрия рук", "°", 14, 0.13),
            ("Наклон корпуса", "°", 9, 0.12),
            ("Время раскрытия", "с", 0.13, 0.12),
            ("Время возврата", "с", 0.13, 0.12),
        ),
    ),
    **CALISTHENICS,
}


def required(ex, athlete):
    pts = CATALOG[ex].points
    return (*pts, 13 + athlete.side(ex)) if CATALOG[ex].sport == "Бокс" else pts


def choices(ex, count):
    if count not in CATALOG[ex].counts:
        raise ValueError("Для этого упражнения выберите одного спортсмена.")
    if ex in CALISTHENICS:
        return [(ex, demo_data()[ex]["name"])] if count == 1 else []
    if ex == "jacks":
        return (
            [("jacks", "Синхронно · CMU 22/23 №16")]
            if count == 2
            else [
                ("jacks", "Участник A · CMU 22 №16"),
                ("jacks2", "Участник B · CMU 23 №16"),
            ]
        )
    return [
        (ex, "Прямой · CMU 14 №1 · фрагмент 1"),
        (ex + "2", "Прямой · CMU 14 №1 · фрагмент 2"),
    ]


@lru_cache(maxsize=1)
def samples():
    return json.loads((ROOT / "motionlab/sport/cmu.json").read_text())


@lru_cache(maxsize=1)
def demo_data():
    return json.loads(
        (ROOT / "motionlab/sport/calisthenics.json").read_text(encoding="utf-8")
    )


def builtin(ex, count, key=None):
    labels = dict(choices(ex, count))
    if not labels:
        raise ValueError("Для двух спортсменов добавьте свой парный видеоэталон.")
    key = key or ex
    if key not in labels:
        raise ValueError("Проверьте упражнение и число участников образца")
    if ex in CALISTHENICS:
        item = demo_data()[key]
        t = np.asarray(item["time"])
        poses = np.zeros((len(t), 1, 33, 4))
        for index, values in item["points"].items():
            poses[:, 0, int(index)] = values
        meta = {k: v for k, v in item.items() if k not in ("time", "points")}
        return t, poses, [Athlete(name=item["name"])], dict(meta, key=key)
    item = samples()["jacks" if ex == "jacks" else key]
    tracks = item["tracks"]
    if count == 1:
        tracks = [tracks[1 if key == "jacks2" else 0]]
    times = np.arange(item["stop"] - item["first"]) / item["rate"]
    poses = np.zeros((len(times), count, 33, 4))
    for j, tr in enumerate(tracks):
        for i, xy in tr.items():
            poses[:, j, int(i), :2] = xy
            poses[:, j, int(i), 3] = 1
    return (
        times,
        poses,
        [Athlete(name="CMU " + str(i + 1)) for i in range(count)],
        dict(
            name=labels[key],
            key=key,
            source=item["source"],
            first=item["first"],
            stop=item["stop"],
            rate=item["rate"],
            note="Демонстрация по оптическим маркерам. Спортивный уровень и стойка не подтверждены.",
        ),
    )
