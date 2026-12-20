"""Локальное состояние MuJoCo, время в секундах."""

import mujoco as mj


class Engine:
    def __init__(self, xml):
        self.xml = xml
        self.m = mj.MjModel.from_xml_string(xml)
        self.d = mj.MjData(self.m)
        self.forward()

    def forward(self):
        mj.mj_forward(self.m, self.d)

    def step(self, n=1):
        mj.mj_step(self.m, self.d, nstep=n)
        self.forward()


def drop():
    return Engine(
        '<mujoco><option timestep="0.001"/><worldbody><body><freejoint/><geom type="sphere" size=".05" mass="1"/></body></worldbody></mujoco>'
    )


if __name__ == "__main__":
    e = drop()
    e.step(100)
    print("Свободное падение, v_z, м/с", e.d.qvel[2])
