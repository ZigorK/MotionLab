import numpy as np

from .physics import Engine, Mount, instruments

PARTS = ("upper", "forearm", "hand")
LENGTHS = (0.31, 0.26, 0.12)
LIMITS = np.array([3.12, 2.65, 1.35])


def arm(lengths=LENGTHS, mounts=None, *, motors=False):
    if len(lengths) != 3 or min(lengths) <= 0:
        raise ValueError("Длины сегментов")
    if mounts is None:
        mounts = [Mount(b, (0, 0, -0.8 * l), body=b) for b, l in zip(PARTS, lengths)]
    if any(m.body not in PARTS for m in mounts):
        raise ValueError("Сегмент")
    bodies = acts = sensors = ""
    for i, (l, b) in enumerate(zip(lengths, PARTS)):
        sites, s = instruments(mounts, b)
        sensors += s
        pos = 0 if i == 0 else -lengths[i - 1]
        bodies += f"""<body name="{b}" pos="0 0 {pos}" gravcomp="1">
        <joint name="{b}" axis="0 -1 0" limited="true" range="{-LIMITS[i]} {LIMITS[i]}" damping=".1" armature=".004"/>
        <geom type="capsule" size="{(0.042, 0.032, 0.04)[i]}" fromto="0 0 0 0 0 {-l}" mass="{(1.9, 1.2, 0.43)[i]}" rgba="{(".19 .42 .66", ".13 .65 .67", ".87 .72 .5")[i]} 1"/>
        <site name="end{i}" pos="0 0 {-l}" size=".035" rgba=".92 .94 1 1"/>{sites}"""
        torque = (65, 35, 8)[i]
        kind = (
            "motor"
            if motors
            else f'position kp="{(180, 95, 24)[i]}" kv="{(15, 4, 0.65)[i]}"'
        )
        acts += (
            f'<{kind} joint="{b}" forcelimited="true" forcerange="{-torque} {torque}"/>'
        )
    return Engine(f"""<mujoco><compiler angle="radian"/><option timestep=".001" integrator="implicitfast"/>
    <worldbody><light pos="0 -2 2"/><camera name="front" pos="0 -2 0" xyaxes="1 0 0 0 0 1" fovy="46"/>
    {bodies}</body></body></body></worldbody><actuator>{acts}</actuator><sensor>{sensors}</sensor></mujoco>""")


def exercise(t, kind):
    a = np.sin(2 * np.pi * 0.5 * t)
    b = 0.5 + 0.5 * a
    if kind == "reach":
        p = np.exp(-(((t % 2 - 0.75) / 0.14) ** 2))
        return np.array([0.6 + 0.95 * p, 1.6 * (1 - p), 0])
    return np.array(
        {
            "lift": [1.4 * b, 0, 0],
            "curl": [0, 2 * b, 0],
            "wrist": [0, 0, a],
            "circle": [1 + 0.6 * a, 1 + 0.6 * np.cos(np.pi * t), 0.4 * a],
        }[kind]
    )
