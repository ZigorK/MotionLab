"""Детектор получает только BGR, размер метки и оптику."""

from time import monotonic

import cv2 as cv
import mujoco as mj
import numpy as np

from .camera import Frame
from .engine import Engine
from .physics import vec

DICT = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)


def tile(bits, cell, cx=0):
    ny, nx = bits.shape
    xml = ""
    for i, j in np.ndindex(bits.shape):
        x = cx + (j - (nx - 1) / 2) * cell
        y = ((ny - 1) / 2 - i) * cell
        col = "1 1 1 1" if bits[i, j] else "0 0 0 1"
        xml += f'<geom type="box" pos="{x} {y} -.001" size="{cell / 2} {cell / 2} .001" rgba="{col}" contype="0" conaffinity="0" mass="0"/>'
    return xml


def target(chess=False):
    if chess:
        art = tile(np.pad(np.indices((7, 10)).sum(0) % 2, 1, constant_values=1), 0.02)
    else:
        art = "".join(
            tile(
                np.pad(
                    cv.aruco.generateImageMarker(DICT, i, 6), 1, constant_values=255
                ),
                0.02,
                x,
            )
            for i, x in [(3, -0.105), (9, 0.105)]
        )
    e = Engine(f"""<mujoco><option timestep=".001"/><visual><headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/></visual>
    <worldbody><body name="disk"><joint axis="0 0 1"/><geom type="box" size=".20 .11 .01" pos="0 0 -.012" mass="1"/>{art}</body></worldbody></mujoco>""")
    e.d.qvel[0] = 0.8
    e.forward()
    return e


class SimulationCameraSource:
    def __init__(
        self,
        e,
        size=(640, 480),
        fps=30,
        pos=(0, 0, 0.7),
        quat=(1, 0, 0, 0),
        fovy=45,
        noise=0,
        seed=1,
    ):
        if not 0 < fps <= 1 / e.m.opt.timestep or not 1 < fovy < 170:
            raise ValueError("Оптика")
        w, h = size
        xml = e.xml.replace(
            "<worldbody>",
            f'<worldbody><camera name="virtual" pos="{vec(pos)}" quat="{vec(quat)}" fovy="{fovy}"/>',
        )
        self.e = Engine(xml)
        self.e.d.qpos[:] = e.d.qpos
        self.e.d.qvel[:] = e.d.qvel
        self.e.d.ctrl[:] = e.d.ctrl
        self.e.d.qfrc_applied[:] = e.d.qfrc_applied
        self.e.forward()
        self.e.m.vis.global_.offwidth = w
        self.e.m.vis.global_.offheight = h
        self.r = mj.Renderer(self.e.m, height=h, width=w)
        self.n = 0
        self.fps = fps
        f = h / (2 * np.tan(np.radians(fovy / 2)))
        self.k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
        self.params = dict(
            source="MuJoCo", K=self.k.tolist(), fps=fps, pos=pos, quat=quat
        )
        self.rng = np.random.default_rng(seed)
        self.noise = noise

    def read(self):
        e = self.e
        count = round((self.n / self.fps - e.d.time) / e.m.opt.timestep)
        if count > 0:
            e.step(count)
        self.r.update_scene(e.d, camera="virtual")
        a = cv.cvtColor(self.r.render(), cv.COLOR_RGB2BGR)
        if self.noise:
            a = np.clip(a + self.rng.normal(0, self.noise, a.shape), 0, 255).astype(
                "uint8"
            )
        f = Frame(a, e.d.time, self.n, self.params, monotonic())
        self.n += 1
        return f

    def close(self):
        self.r.close()


def markers(image, k, side=0.12, dist=None):
    points, ids, _ = cv.aruco.ArucoDetector(DICT).detectMarkers(image)
    result = {}
    if ids is None:
        return result
    xyz = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * side / 2
    for i, pts in zip(ids.ravel(), points):
        ok, r, t = cv.solvePnP(xyz, pts, k, dist)
        if ok:
            result[int(i)] = (pts[0], cv.Rodrigues(r)[0], t.ravel())
    return result


def relative(a, b):
    return float(np.arccos(np.clip(a[1][:, 0] @ b[1][:, 0], -1, 1)))


if __name__ == "__main__":
    from .session import folder

    root = folder()
    root.mkdir(parents=True)
    s = SimulationCameraSource(target())
    rows = []
    try:
        for i in range(60):
            f = s.read()
            m = markers(f.image, s.k)
            if i == 0:
                cv.imwrite(str(root / "markers.png"), f.image)
            for key, (_, r, t) in m.items():
                rows.append([f.time, key, *t, np.arctan2(-r[1, 0], r[0, 0])])
    finally:
        s.close()
    np.savetxt(
        root / "trajectory.csv",
        rows,
        delimiter=",",
        header="t,id,x,y,z,yaw",
        comments="",
    )
    print(root, len(rows), "из 120")
