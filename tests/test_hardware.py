import subprocess, shutil
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from motionlab.electronics import Profile, lsm_registers
from motionlab.experiments import Config, run


def test_device():
    t, d, r = run(Config(seconds=1, profile=Profile(fs=208, lsm6dsox=True)))
    np.testing.assert_allclose(np.diff(t), 1 / 208)
    np.testing.assert_allclose(d["raw"][:, 0], d["code"][:, 0] * 0.000122 * 9.80665)
    a = lsm_registers([1, 2, 3, 4, 5, 6])
    assert a[0x22] == 4 and a[0x28] == 1


@pytest.mark.skipif(not shutil.which("kicad-cli"), reason="Нужен KiCad")
def test_netlist(tmp_path):
    p = tmp_path / "board.xml"
    subprocess.run(
        [
            "kicad-cli",
            "sch",
            "export",
            "netlist",
            "--format",
            "kicadxml",
            "-o",
            str(p),
            "hardware/MotionLab.kicad_sch",
        ],
        check=True,
    )
    nets = {
        n.get("name").strip("/"): {v.get("ref") + "." + v.get("pin") for v in n}
        for n in ET.parse(p).findall(".//net")
    }
    for name, pins in {
        "SCL": "J1.3 R1.2 U1.13",
        "SDA": "J1.4 R2.2 U1.14",
        "3V3": "C1.1 C2.1 J1.1 R1.1 R2.1 U1.5 U1.8 U1.12",
        "GND": "C1.2 C2.2 J1.2 U1.1 U1.2 U1.3 U1.6 U1.7",
    }.items():
        assert nets[name] == set(pins.split())
