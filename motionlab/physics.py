"""Динамический стенд. Скорость задаётся один раз как начальное условие."""

from dataclasses import dataclass
from math import pi

import numpy as np

from .engine import Engine


@dataclass(frozen=True)
class Mount:
    name: str = "imu"
    pos: tuple = (0, 0, 0)
    quat: tuple = (1, 0, 0, 0)  # wxyz
    body: str = "table"


def vec(x):
    return " ".join(map(str, x))


def bench(
    mode="spring",
    mounts=(Mount(),),
    freq=1.0,
    amplitude=0.08,
    axis=(0, 0, 1),
    speed=0.0,
    force=0.0,
    dt=0.001,
):
    if freq <= 0 or dt <= 0 or np.linalg.norm(axis) < 1e-10:
        raise ValueError("Проверьте параметры стенда")
    k = (2 * pi * freq) ** 2
    joint = {
        "spring": f'<joint type="slide" axis="1 0 0" stiffness="{k}"/>',
        "linear": '<joint type="slide" axis="1 0 0"/>',
        "spin": f'<joint axis="{vec(axis)}"/>',
        "pendulum": '<joint axis="0 1 0"/>',
        "rest": "",
    }[mode]
    geom = '<geom type="box" size=".07 .07 .07" mass="1" rgba=".1 .5 .8 1"/>'
    if mode == "pendulum":
        geom = '<geom type="sphere" pos="0 0 -.5" size=".04" mass="1"/><geom type="capsule" fromto="0 0 0 0 0 -.5" size=".006" mass="0"/>'
    sites, sensors = instruments(mounts, "table")
    floor_z = -0.63 if mode == "pendulum" else -0.09
    scenery = f"""<geom type="plane" size="0 0 .01" pos="0 0 {floor_z}" material="grid" contype="0" conaffinity="0"/>"""
    if mode == "pendulum":
        scenery += '<geom type="cylinder" size=".025 .08" euler="90 0 0" contype="0" conaffinity="0" rgba=".7 .8 .9 1"/>'
    if mode in ("linear", "spring"):
        for y in (-0.05, 0.05):
            scenery += f'<geom type="box" size=".65 .006 .009" pos="0 {y} -.08" rgba=".45 .59 .72 1" contype="0" conaffinity="0"/>'
    # Реперы не участвуют в динамике и не изменяют тензор инерции.
    geom += (
        '<geom type="box" mass="0" size=".05 .006 .003" pos="0 0 .071" rgba="1 .62 .2 1" contype="0" conaffinity="0"/>'
        if mode != "pendulum"
        else ""
    )
    e = Engine(f"""<mujoco><option timestep="{dt}" gravity="0 0 -9.81"/>
    <asset><texture type="2d" name="tiles" builtin="checker" rgb1=".13 .19 .26" rgb2=".16 .23 .32" width="128" height="128"/>
    <material name="grid" texture="tiles" texrepeat="5 5" texuniform="true" reflectance=".07"/></asset>
    <worldbody>{scenery}
    <light pos="0 -2 3"/><body name="table">{joint}{geom}{sites}</body>
    </worldbody><sensor>{sensors}</sensor></mujoco>""")
    if mode == "spring":
        e.d.qvel[0] = amplitude * 2 * pi * freq
    elif mode == "spin":
        e.d.qvel[0] = speed
    elif mode == "linear":
        e.d.qfrc_applied[0] = force
    elif mode == "pendulum":
        e.d.qpos[0] = amplitude
    e.forward()
    return e


def instruments(mounts, body):
    import re

    sites = sensors = ""
    for s in mounts:
        if s.body != body:
            continue
        if not re.fullmatch("[A-Za-z][A-Za-z_0-9]*", s.name):
            raise ValueError("ID")
        sites += f'<site name="{s.name}" pos="{vec(s.pos)}" quat="{vec(s.quat)}" size=".018" rgba="1 .5 .1 1"/>'
        for kind in ("accelerometer", "gyro"):
            sensors += f'<{kind} name="{s.name}_{kind}" site="{s.name}"/>'
    return sites, sensors
