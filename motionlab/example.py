"""Детерминированная репетиция без устройств. Тот же тракт, что и у сцены руки."""

from .arm import LENGTHS
from .arm_report import prepare
from .experiments import Config
from .session import motion


def generate(stop=lambda: False):
    opts = {
        "source": "exercise",
        "preview": False,
        "kin": False,
        "right": True,
        "control": "smooth",
        "exercise": "curl",
        "lengths": LENGTHS,
        "coeff": None,
        "config": Config(mode="arm", seconds=6),
    }
    path = motion(opts, None, stop, lambda: False, lambda: False)
    if stop():
        raise InterruptedError("Пример остановлен")
    return prepare(path)


if __name__ == "__main__":
    from .replay_study import compare_recording

    result = generate()
    print("Отчёт", result.root / "arm_report.html", flush=True)
    print("Сравнение", compare_recording(result.root)[0])
