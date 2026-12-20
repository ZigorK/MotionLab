import numpy as np


def ideal(engine, name="imu"):
    return np.concatenate(
        [engine.d.sensor(f"{name}_{kind}").data for kind in ("accelerometer", "gyro")]
    )


def record(e, seconds, name="imu"):
    n = round(seconds / e.m.opt.timestep)
    if n < 1:
        raise ValueError("Малая длительность")
    t = np.empty(n)
    data = np.empty((n, 6))
    for i in range(n):
        t[i] = e.d.time
        data[i] = ideal(e, name)
        e.step()
    return t, data
