import json
from pathlib import Path

import cv2 as cv
import numpy as np


def board():
    return np.array(
        [[x * 0.02, y * 0.02, 0] for y in range(6) for x in range(9)], np.float32
    )


def corners(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    ok, pts = cv.findChessboardCornersSB(gray, (9, 6))
    return pts if ok else None


def calibrate(images, path, source):
    points = []
    size = None
    for im in images:
        if size and im.shape[1::-1] != size:
            raise ValueError("Разные разрешения")
        size = im.shape[1::-1]
        xy = corners(im)
        if xy is not None and all(
            np.linalg.norm(xy - old) / np.sqrt(54) > 5 for old in points
        ):
            points.append(xy)
    if len(points) < 8:
        raise ValueError(f"Разных видов доски {len(points)}, нужно минимум 8")
    rms, k, d, _, _ = cv.calibrateCamera(
        [board()] * len(points), points, size, None, None
    )
    if not np.isfinite(rms):
        raise ValueError("Проверьте изображения")
    Path(path).write_text(
        json.dumps(
            dict(
                size=size,
                source=source,
                K=k.tolist(),
                D=d.tolist(),
                rms=rms,
                count=len(points),
            ),
            indent=2,
        )
    )
    return rms


def intrinsics(path, frame):
    p = json.loads(Path(path).read_text())
    if tuple(p["size"]) != frame.size or p["source"] != frame.params["source"]:
        raise ValueError("Изменились камера или разрешение. Повторите калибровку")
    return np.array(p["K"]), np.array(p["D"])


def extrinsics(image, k, d):
    pts = corners(image)
    if pts is None:
        raise ValueError("Шаблон не обнаружен")
    ok, r, t = cv.solvePnP(board(), pts, k, d)
    if not ok:
        raise ValueError("Не определена поза доски")
    return cv.Rodrigues(r)[0], t.ravel()


def plane(pixels, k, d, R, t):
    rays = cv.undistortPoints(
        np.asarray(pixels, float).reshape(-1, 1, 2), k, d
    ).reshape(-1, 2)
    rays = np.column_stack([rays, np.ones(len(rays))]) @ R
    origin = -R.T @ t
    if np.any(abs(rays[:, 2]) < 1e-8):
        raise ValueError("Нет пересечения")
    return (origin - origin[2] * rays / rays[:, 2, None])[:, :2]


class Pose:
    def __init__(self, path="pose.task", num_poses=1):
        import mediapipe as mp

        if path=="pose.task":
            path=Path(__file__).resolve().parents[1]/path
        self.mp = mp
        v = mp.tasks.vision
        opt = v.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=v.RunningMode.VIDEO,
            num_poses=num_poses,
        )
        self.model = v.PoseLandmarker.create_from_options(opt)
        self.last = -1

    def detect(self, image, t):
        poses = self.detect_all(image, t)
        return poses[0] if poses else None

    def detect_all(self, image, t):
        mp = self.mp
        stamp = round(t * 1000)
        if stamp <= self.last:
            raise ValueError("Нарушена хронология")
        self.last = stamp
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        res = self.model.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp
        )
        h, w = image.shape[:2]
        return [
            np.array([[p.x * w, p.y * h, p.z, min(p.visibility, p.presence)] for p in person])
            for person in res.pose_landmarks
        ]

    def close(self):
        self.model.close()


def overlay(im, p):
    if p is None:
        return
    for i, j in [
        (11, 12),
        (11, 23),
        (23, 24),
        (12, 24),
        (11, 13),
        (13, 15),
        (15, 19),
        (12, 14),
        (14, 16),
        (16, 20),
    ]:
        if min(p[i, 3], p[j, 3]) < 0.55:
            continue
        a, b = p[[i, j], :2].astype(int)
        cv.line(im, a, b, (90, 230, 180), 3)
        for v in (a, b):
            cv.circle(im, v, 5, (10, 170, 255), -1)
