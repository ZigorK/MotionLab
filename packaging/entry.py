"""Portable entry points. Tests run without any input device."""

import os
import sys
import runpy
import tempfile
from pathlib import Path
from multiprocessing import freeze_support


def main():
    freeze_support()
    from motionlab.sport import ROOT
    from motionlab.sport.store import base

    os.environ["PATH"] = str(ROOT / "tools") + os.pathsep + os.environ.get("PATH", "")
    if "--check" in sys.argv:
        from motionlab.studio.app import Studio, W
        from motionlab.sport.store import Store
        from time import monotonic, sleep
        from motionlab.gui import Window
        from motionlab.example import generate
        from motionlab.studio.results import Results

        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            app = W.QApplication([])
            w = Studio(Store(Path(tmp)))
            w.show()
            app.processEvents()
            from motionlab.sport.motion import standard
            from motionlab.studio.widgets import SportCard

            cards = w.canvas.findChildren(SportCard)
            if len(cards) != 3 or any(card.image.isNull() for card in cards):
                raise RuntimeError("Проверьте изображения карточек")
            for ex in ("pushup", "pullup"):
                if len(standard(ex, 1)["people"][0]) != 1:
                    raise RuntimeError("Проверьте демонстрацию " + ex)
            w.guide()
            w.library()
            app.processEvents()
            w.home()

            def wait():
                start = monotonic()
                while w.worker and monotonic() - start < 180:
                    app.processEvents()
                    sleep(0.01)
                if w.worker:
                    w.worker.requestInterruption()
                    w.worker.wait()
                    raise RuntimeError("Превышено время проверки приложения")
                if w.error or w.message.isVisible():
                    raise RuntimeError(w.error or w.message.text())

            w.sample()
            wait()
            w.flow.finish()
            wait()
            (data,) = w.db.items("history")
            reps = list(map(len, data["people"]))
            if reps[0] < 4 or data["quality"]["frames"] != 180:
                raise RuntimeError("Проверка видеопримера")
            w.history()
            Results(w, data)
            w.result.rep.setCurrentIndex(1)
            w.result.view.step(1)
            for _ in range(25):
                app.processEvents()
                sleep(0.02)
            if w.result.view.left.pic is None or w.result.view.right.pic is None:
                raise RuntimeError("Проверка двух видеодорожек")
            w.close()
            window = Window()
            window.show()
            app.processEvents()
            exercise = generate()
            if exercise.report["frames"] != 180:
                raise RuntimeError("Проверка лаборатории")
            window.close()
            app.processEvents()
            if sys.stdout:
                print("MotionLab OK", reps, data["scores"], flush=True)
            os.chdir(ROOT)
        return 0
    if "--lab" in sys.argv or sys.argv[1:3] == ["-m", "motionlab.paired_capture"]:
        base().mkdir(parents=True, exist_ok=True)
        os.chdir(base())
        if "--lab" not in sys.argv:
            sys.argv = sys.argv[2:]
            runpy.run_module("motionlab.paired_capture", run_name="__main__")
            return 0
        from motionlab.gui import main as launch
    else:
        from motionlab.studio.app import main as launch
    return launch()


if __name__ == "__main__":
    raise SystemExit(main())
