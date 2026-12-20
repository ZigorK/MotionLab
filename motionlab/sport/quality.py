"""Эвристики качества кадра с явным отказом при потере обязательных измерений."""

from collections import Counter

import cv2 as cv
import numpy as np

from .catalog import CATALOG, required
from .people import torso

DARK = "Слишком темно. Поставьте источник света перед собой."
BRIGHT = "Пересвет. Снизьте яркость или смените фон."
BLUR = "Кадр размыт. Проверьте фокус и свет."
CROP = "Нужные суставы у края кадра. Отойдите от камеры."
POINT = "Не видны суставы. Избегайте перекрытий и проверьте выбор руки."
SMALL = "Слишком мелкий силуэт. Приблизьтесь к камере."
VIEW = "Проверьте ракурс. "
SHAKE = "Камера заметно движется. Зафиксируйте её."


def image_quality(image, previous=None):
    h, w = image.shape[:2]
    gray = cv.cvtColor(
        cv.resize(image, (256, 144), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
    )
    bad = []
    warn = []
    if min(h, w) < 240:
        bad.append("Слишком низкое разрешение. Выберите 720p или выше.")
    elif min(h, w) < 720:
        warn.append("Разрешение ниже 720p. Положение кистей может быть неточным.")
    level = gray.mean()
    if level < 32:
        bad.append(DARK)
    elif level > 232:
        bad.append(BRIGHT)
    if cv.Laplacian(gray, cv.CV_32F).var() < 14:
        bad.append(BLUR)
    if previous is not None:
        # Большие согласованные смещения в трёх углах вероятнее связаны с камерой.
        shifts = []
        for x in (0, 184):
            for y in (0, 80):
                roi = np.s_[y : y + 64, x : x + 72]
                delta, quality = cv.phaseCorrelate(
                    previous[roi].astype("f"), gray[roi].astype("f")
                )
                if quality > 0.33:
                    shifts.append(delta)
        if len(shifts) >= 3:
            delta = np.median(shifts, axis=0)
            if (
                np.linalg.norm(delta) > 3
                and (np.linalg.norm(shifts - delta, axis=1) < 2).sum() >= 3
            ):
                bad.append(SHAKE)
    return bad, warn, gray


def pose_quality(ex, person, p, size):
    if p is None:
        return POINT
    ids = list(required(ex, person))
    if ex in ("pushup", "pullup"):
        from .calisthenics import push_chain, view_ok, visibility

        if ex == "pushup":
            ids += push_chain(int(visibility(p, push_chain).argmax()))
        if p[ids, 3].min() < 0.5:
            return "Не удалось увидеть руки или ноги целиком. Отодвиньте камеру и проверьте свет."
        if not view_ok(ex, p):
            return VIEW + CATALOG[ex].view
    pts = p[ids]
    if not np.isfinite(pts).all() or pts[:, 3].min() < 0.50:
        return POINT
    xy = pts[:, :2] / size
    if xy.min() < 0.01 or xy.max() > 0.99:
        return CROP
    _, length = torso(p)
    if length < 42 or length < 0.1 * min(size):
        return SMALL
    if ex in ("pushup", "pullup"):
        return ""
    width = np.linalg.norm(p[11, :2] - p[12, :2]) / length
    # При подъёме рук плечевые маркеры сближаются, проверяем также таз.
    pelvis = np.linalg.norm(p[23, :2] - p[24, :2]) / length
    if (ex == "jacks" and width < 0.37 and pelvis < 0.25) or (
        ex != "jacks" and width > 0.76
    ):
        return VIEW + CATALOG[ex].view
    for side in (0, 1) if ex == "jacks" else [person.side(ex)]:
        if (
            np.linalg.norm(p[11 + side, :2] - p[13 + side, :2]) < length * 0.16
            or np.linalg.norm(p[13 + side, :2] - p[15 + side, :2]) < length * 0.12
        ):
            return VIEW + CATALOG[ex].view
    return ""


def frequency(ex, fps):
    profile = CATALOG[ex]
    if fps < profile.min_fps * 0.96:
        return (
            False,
            f"Нужно от {profile.min_fps} кадр/с. Сейчас {fps:.1f}. Выберите другой режим или видео.",
        )
    if fps < profile.recommend * 0.96:
        return (
            True,
            f"Для быстрых фаз желательно {profile.recommend} кадр/с. Сейчас {fps:.1f}.",
        )
    return True, ""


def summarize(ex, fps, issues, warnings, valid):
    ok, note = frequency(ex, fps)
    counts = Counter(issues)
    ratios = np.mean(valid, axis=0).tolist() if len(valid) else [0.0]
    reasons = [f"{k} ({v} кадр.)" for k, v in counts.most_common(5)]
    if not ok:
        reasons.insert(0, note)
    if ok and note:
        warnings = [note, *warnings]
    return dict(
        ok=bool(ok and min(ratios) >= 0.60),
        coverage=ratios,
        problems=reasons,
        warnings=list(dict.fromkeys(warnings)),
        fps=float(fps),
    )
