"""Две шкалы времени, связаны только в пределах сопоставленных фаз."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import cv2 as cv
import numpy as np

from ..sport.catalog import builtin
from ..sport.pipeline import load_tracks
from ..sport.video import Clip, frames
from .widgets import Switch, C, G, W, button, combo, label, row

POOL = ThreadPoolExecutor(3)
BONES = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
)


def render(image, poses=None, standalone=False):
    im = image.copy()
    if poses is not None:
        for i, p in enumerate(poses):
            color = [(87, 104, 255), (71, 178, 255)][i % 2]
            thick = max(2, im.shape[1] // 360)
            for a, b in BONES:
                if min(p[a, 3], p[b, 3]) < 0.5:
                    continue
                q, r = [tuple(np.rint(p[j, :2]).astype(int)) for j in (a, b)]
                cv.line(im, q, r, color, thick * (4 if standalone else 1), cv.LINE_AA)
                for xy in [q, r]:
                    cv.circle(im, xy, thick * 2, (244, 255, 255), -1, cv.LINE_AA)
            if p[11, 3] >= 0.5:
                x, y = np.int32(p[11, :2])
                cv.putText(
                    im,
                    "AB"[i],
                    (int(x), int(y) - 15),
                    cv.FONT_HERSHEY_DUPLEX,
                    0.75,
                    color,
                    2,
                    cv.LINE_AA,
                )
                if standalone and p[0, 3] > 0.5:
                    cv.circle(im, tuple(p[0, :2].astype(int)), 15, color, 3, cv.LINE_AA)
    return im


def skeleton(ex, count, key):
    t, p, _, _ = builtin(ex, count, key)
    xy = p[..., :2]
    selected = xy[p[..., 3] > 0.1]
    lo, hi = selected.min(0), selected.max(0)
    xy[:] = (xy - (lo + hi) / 2) * min(550 / (hi[0] - lo[0]), 294 / (hi[1] - lo[1])) + [
        320,
        180,
    ]
    return t, p


class Screen(W.QWidget):
    def __init__(self, msg=""):
        super().__init__()
        self.msg = msg
        self.pic = None
        self.setMinimumSize(180, 168)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)

    def feed(self, im):
        if im is None:
            return
        h, w = im.shape[:2]
        self.pic = G.QImage(im.data, w, h, im.strides[0], G.QImage.Format_BGR888).copy()
        self.update()

    def paintEvent(self, event):
        qp = G.QPainter(self)
        qp.setRenderHint(G.QPainter.Antialiasing)
        qp.setPen(C.Qt.NoPen)
        qp.setBrush(G.QColor("#17181b"))
        qp.drawRoundedRect(self.rect(), 10, 10)
        if self.pic:
            size = self.pic.size().scaled(self.size(), C.Qt.KeepAspectRatio)
            r = C.QRect(C.QPoint(), size)
            r.moveCenter(self.rect().center())
            qp.setRenderHint(G.QPainter.SmoothPixmapTransform)
            qp.drawImage(r, self.pic)
        else:
            qp.setPen(G.QColor("#eaf5ee"))
            qp.drawText(self.rect(), C.Qt.AlignCenter | C.Qt.TextWordWrap, self.msg)
        qp.end()


class Track:
    def __init__(self, src=None, pose=None, mirror=False):
        self.src, self.pose, self.mirror = src, pose, mirror
        self.iterator = self.frame = self.previous = None

    def at(self, t, overlay):
        if self.src:
            # Cache the bracket, including the frame *before* t. VFR and single
            # backwards steps must not use a fixed time tolerance.
            if (
                self.frame is None
                or t < (self.previous or self.frame).time - 1e-7
                or t > self.frame.time + 0.42
            ):
                if self.iterator:
                    self.iterator.close()
                self.iterator = frames(
                    self.src,
                    max(0, min(self.src.duration, t) - 2 / self.src.fps),
                    mirror=self.mirror,
                )
                self.frame = next(self.iterator)
                self.previous = None
            while self.frame.time + 1e-7 < t:
                try:
                    following = next(self.iterator)
                except StopIteration:
                    break
                self.previous, self.frame = self.frame, following
            shown = self.frame
            if self.previous and abs(t - self.previous.time) < abs(t - shown.time):
                shown = self.previous
            im = shown.image
            t = shown.time
        else:
            im = np.full((360, 640, 3), [32, 28, 27], dtype=np.uint8)
        if self.pose is not None and (not self.src or overlay):
            times, poses = self.pose
            i = int(np.searchsorted(times, t))
            if i >= len(times) or (i and t - times[i - 1] < times[i] - t):
                i -= 1
            if abs(times[i] - t) < 0.15:
                return render(im, poses[i], not self.src)
        return im


def from_saved(meta, store, key):
    clip = None
    tracks = None
    if key and (path := store.path("tracks", key)).is_file():
        tracks = load_tracks(path)
    if meta and Path(meta["path"]).is_file():
        clip = Clip(**{k: meta[k] for k in Clip.__annotations__})
    if not clip and tracks:
        _, p = tracks
        size = np.array([meta["width"], meta["height"]])
        factor = min(np.array([640, 360]) / size)
        p[..., :2] = p[..., :2] * factor + ([640, 360] - size * factor) / 2
    return Track(clip, tracks, meta.get("mirror", False) if meta else False)


class Player(W.QWidget):
    def __init__(self, track, start, stop, overlay=True, other=None):
        super().__init__()
        self.track, self.other = track, other
        self.start, self.stop = start, stop
        self.t = start
        self.future = None
        self.last = None
        self.dirty = True
        self.alignment = None
        self.alignments = []
        self.toggle = button("▶  Пуск", self.play, "primary")
        self.rates = combo(["0.25 ×", "0.5 ×", "1 ×", "1.5 ×", "2 ×"])
        self.rates.setCurrentIndex(2)
        self.rates.setFixedWidth(116)
        self.check = Switch("Скелет")
        self.check.setChecked(overlay)
        self.check.toggled.connect(self.refresh)
        self.bar = W.QSlider(C.Qt.Horizontal)
        self.bar.setRange(round(start * 1000), round(stop * 1000))
        self.bar.valueChanged.connect(lambda value: self.seek(value / 1000))
        self.clock = label("")
        self.left = Screen("Открываю видео…")
        self.right = Screen("Образец")
        l = W.QVBoxLayout(self)
        l.setContentsMargins(0, 0, 0, 0)
        screens = row((self.left, 1), (self.right, 1)) if other else self.left
        screens.setMinimumHeight(222)
        l.addWidget(screens, 1)
        l.addWidget(row((self.bar, 1), self.clock))
        controls = row(self.toggle, None, self.rates, self.check)
        controls.layout().setSpacing(6)
        self.controls = controls.layout()
        l.addWidget(controls)
        if track.pose is not None:
            self.steps = []
            for key, direction in [(C.Qt.Key_Left, -1), (C.Qt.Key_Right, 1)]:
                keypress = G.QShortcut(G.QKeySequence(key), self)
                keypress.setContext(C.Qt.WidgetWithChildrenShortcut)
                keypress.activated.connect(lambda d=direction: self.step(d))
                self.steps.append(keypress)
            self.setFocusPolicy(C.Qt.StrongFocus)
            self.bar.setToolTip("Клавиши ← и → перемещают на один кадр")
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(25)
        self.seek(start)

    def step(self, direction):
        self.pause()
        t = self.track.pose[0]
        index = (
            np.searchsorted(t, self.t + 1e-7, "right")
            if direction > 0
            else np.searchsorted(t, self.t - 1e-7, "left") - 1
        )
        self.seek(t[np.clip(index, 0, len(t) - 1)])

    def refresh(self, *args):
        self.dirty = True

    def seek(self, t):
        self.t = max(self.start, min(t, self.stop))
        with C.QSignalBlocker(self.bar):
            self.bar.setValue(round(self.t * 1000))
        self.clock.setText(f"{self.t:.3f} / {self.stop:.3f} с")
        self.refresh()

    def pause(self):
        self.last = None
        self.toggle.setText("▶  Пуск")

    def play(self):
        if self.last is not None:
            self.pause()
        else:
            if self.t >= self.stop - 0.01:
                self.seek(self.start)
            self.last = monotonic()
            self.toggle.setText("Ⅱ  Пауза")

    def tick(self):
        if not self.isVisible():
            self.pause()
            return
        if self.last is not None:
            now = monotonic()
            self.seek(
                self.t + (now - self.last) * float(self.rates.currentText().split()[0])
            )
            self.last = now
            if self.t >= self.stop:
                self.pause()
        if self.future:
            if not self.future.done():
                return
            try:
                a, b = self.future.result()
                self.left.feed(a)
                self.right.feed(b)
            except Exception:
                self.left.msg = "Кадр недоступен. Проверьте путь к исходному файлу."
                self.left.update()
                self.pause()
            self.future = None
        if not self.dirty:
            return
        self.dirty = False
        t = self.t
        other_t = t - self.start
        alignment = self.alignment
        if self.alignments:
            alignment = min(
                self.alignments, key=lambda a: max(0, a[0][0] - t, t - a[-1][0])
            )
        if alignment is not None:
            x, y = np.asarray(alignment).T
            other_t = np.interp(t, x, y)
        overlay = self.check.isChecked()
        a, b = self.track, self.other
        self.future = POOL.submit(
            lambda: (a.at(t, overlay), b.at(other_t, overlay) if b else None)
        )


class Cut(W.QDialog):
    def __init__(self, parent, clip, allow_pair):
        super().__init__(parent)
        self.resize(810, 590)
        self.setWindowTitle("Участок видео")
        layout = W.QVBoxLayout(self)
        layout.addWidget(
            label(
                f"{Path(clip.path).name}   ·   {clip.width} × {clip.height}   ·   {clip.codec.upper()}   ·   {clip.fps:.1f} кадр/с"
                + (" · переменная частота" if clip.variable else ""),
                "h2",
                True,
            )
        )
        self.player = Player(Track(clip), 0, clip.duration)
        self.player.check.hide()
        layout.addWidget(self.player, 1)
        self.a, self.b = W.QDoubleSpinBox(), W.QDoubleSpinBox()
        for w in (self.a, self.b):
            w.setDecimals(3)
            w.setRange(0, clip.duration)
            w.setSingleStep(0.1)
            w.setSuffix(" с")
        self.b.setValue(clip.duration)
        layout.addWidget(
            row(
                button("Начало здесь", lambda: self.a.setValue(self.player.t)),
                self.a,
                None,
                button("Конец здесь", lambda: self.b.setValue(self.player.t)),
                self.b,
            )
        )
        self.mirror = Switch("Исправить зеркальную запись")
        self.mirror.toggled.connect(self.flip)
        self.swap = Switch("A справа, B слева")
        self.swap.setVisible(allow_pair)
        layout.addWidget(
            row(
                self.mirror,
                self.swap,
                None,
                button("Отмена", self.reject),
                button("Выбрать отрезок", self.done_cut, "primary"),
            )
        )

    def flip(self, value):
        self.player.track = Track(self.player.track.src, mirror=value)
        self.player.refresh()

    def done_cut(self):
        if self.b.value() - self.a.value() < 0.3:
            return W.QMessageBox.information(
                self, "Отрезок", "Выберите хотя бы 0,3 с с полным повтором."
            )
        self.accept()

    def options(self):
        return dict(
            start=self.a.value(),
            end=self.b.value(),
            mirror=self.mirror.isChecked(),
            swap=self.swap.isChecked(),
        )
