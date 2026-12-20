"""ID закрепляется слева направо по корпусу. Нет распознавания лиц."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

FIELDS = {
    "height": "Рост",
    "mass": "Масса, кг",
    "upper": "Плечо",
    "forearm": "Предплечье",
    "palm": "Кисть",
    "arm": "Рука целиком",
    "leg": "Нога",
    "width": "Ширина плеч",
}


@dataclass
class Athlete:
    name: str = "Гость"
    height: float = 0
    mass: float = 0
    upper: float = 0
    forearm: float = 0
    palm: float = 0
    arm: float = 0
    leg: float = 0
    width: float = 0
    hand: str = "Не указана"
    stance: str = "Левая впереди"
    level: str = "Не указан"

    @classmethod
    def load(cls, entry):
        return cls(**{k: v for k, v in entry.items() if k in cls.__annotations__})

    def data(self):
        if not self.name.strip():
            raise ValueError("Укажите имя или псевдоним")
        for key in FIELDS:
            val = getattr(self, key)
            if val and not 0 < val <= (400 if key == "mass" else 270):
                raise ValueError(f"{FIELDS[key]} — проверьте единицы ввода")
        if (
            self.arm
            and self.upper
            and self.forearm
            and self.arm < self.upper + self.forearm
        ):
            raise ValueError(
                "Длина всей руки должна включать плечо, предплечье и кисть"
            )
        return asdict(self)

    def side(self, exercise):
        return int((self.stance == "Правая впереди") != (exercise == "cross"))

    def arm_ratio(self):
        """Доля плеча до запястья. None означает оценку по видео."""
        lower = self.forearm
        if not lower and self.arm and self.palm:
            lower = self.arm - self.upper - self.palm
        if self.upper > 0 and lower > 0:
            return self.upper / (self.upper + lower)

    def leg_ratio(self):
        return self.leg / self.width if self.leg and self.width else None


def torso(p):
    pts = p[[11, 12, 23, 24], :2]
    return pts.mean(0), max(1.0, np.linalg.norm(pts[:2].mean(0) - pts[2:].mean(0)))


class Tracker:
    def __init__(self, count, swap=False):
        self.count = count
        self.swap = swap
        self.last = None
        self.issue = ""
        self.locked = False

    def update(self, t, poses):
        self.issue = ""
        empty = [None] * self.count
        if self.locked:
            self.issue = "Потеряны роли после перекрытия. Начните новый отрезок."
            return empty
        people = [p for p in poses if np.min(p[[11, 12, 23, 24], 3]) >= 0.45]
        if len(people) != self.count:
            self.issue = f"Участников видно {len(people)} из {self.count}. Проверьте число и расположение."
            return empty
        centres, scale = map(np.array, zip(*(torso(p) for p in people)))
        if (
            self.count == 2
            and np.linalg.norm(centres[0] - centres[1]) < 0.7 * scale.mean()
        ):
            self.issue = "Спортсмены перекрывают друг друга. Разойдитесь."
            return empty
        if self.last is None:
            order = np.argsort(centres[:, 0])
            if self.swap:
                order = order[::-1]
            v = np.zeros_like(centres)
        else:
            stamp, prev, size, speed = self.last
            dt = t - stamp
            if dt <= 0:
                raise ValueError("Метки времени должны возрастать")
            if dt > 0.65 and self.count == 2:
                self.locked = True
                self.issue = (
                    "После потери людей нельзя подтвердить роли. Начните новый отрезок."
                )
                return empty
            pred = prev + speed * min(dt, 0.18)
            cost = np.linalg.norm(pred[:, None] - centres[None, :], axis=2) / size[
                :, None
            ] + 0.35 * abs(np.log(scale[None, :] / size[:, None]))
            rows, order = linear_sum_assignment(cost)
            if (
                self.count == 2
                and abs(cost[rows, order].sum() - cost[rows, order[::-1]].sum()) < 0.35
            ):
                self.issue = "Не различаю спортсменов. Проверьте роли."
                return empty
            if np.max(cost[rows, order]) > 0.7 + 2 * dt:
                self.issue = "Потерян спортсмен. Вернитесь в кадр."
                return empty
            v = 0.65 * speed + 0.35 * (centres[order] - prev) / dt
        self.last = t, centres[order], scale[order], v
        return [people[i] for i in order]
