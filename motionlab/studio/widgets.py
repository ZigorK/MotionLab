import traceback

from PySide6 import QtCore as C
from PySide6 import QtGui as G  # noqa: F401 - shared Qt namespace
from PySide6 import QtWidgets as W
from PySide6.QtSvgWidgets import QSvgWidget

from ..sport import ROOT

ART = ROOT / "motionlab/studio"
CSS = """
QWidget {background:transparent;color:#f6f6f7;font:14px 'Manrope','Segoe UI',sans-serif}
QWidget#shell,QScrollArea,QWidget#canvas{background:#0d0e10;border:none}
QFrame#rail{background:#151619;border-right:1px solid #25262a}
QFrame#hero,QFrame#card{background:#191a1e;border:1px solid #2e3036;border-radius:17px}
QFrame#soft{background:#1b1c21;border-radius:13px}
QLabel#brand{font-size:23px;font-weight:800;letter-spacing:-1px}
QLabel#title{font-size:34px;font-weight:800;letter-spacing:-1px}
QLabel#h2{font-size:19px;font-weight:750}
QLabel#metric{font-size:21px;font-weight:750;color:#ffffff}
QLabel#tag{font-size:12px;font-weight:800;letter-spacing:1px;color:#b9bbc4}
QLabel#lime{font-size:12px;font-weight:700;color:#c1c6cb}
QLabel#muted{color:#b4b6c0;font-size:14px}
QLabel#warn{color:#ffce9d;background:#37261f;border-radius:10px;padding:12px}
QLabel#good{color:#b2e8ce;background:#182d27;border-radius:10px;padding:12px}
QPushButton{font-weight:700;background:#292b31;padding:10px 15px;min-height:21px;border:1px solid #41434b;border-radius:11px}
QPushButton:hover{background:#373940;border-color:#707481}
QPushButton#primary,QPushButton#accent{background:#dc3035;color:white;border:1px solid #ee4146}
QPushButton#primary:hover,QPushButton#accent:hover{background:#f13a40}
QPushButton#nav{background:transparent;font-weight:600;color:#c0c2cc;text-align:left;border:1px solid transparent;padding:12px 9px}
QPushButton#nav:hover{background:#24252c;color:white}
QPushButton#nav:checked{background:#392022;border-color:#613035;color:#ff8082}
QPushButton#nav[compact="true"]{text-align:center;padding:9px 0}
QPushButton#danger{background:#451f25;color:#ffbabe;border-color:#7c3339}
QPushButton#danger:hover{background:#72282e}
QPushButton:pressed,QPushButton#primary:pressed{background:#881923}
QPushButton:focus,QPushButton#primary:focus,QPushButton#nav:focus,QCheckBox:focus{border:1px solid #f6a4a4}
QPushButton:disabled,QPushButton#primary:disabled,QPushButton#nav:disabled,QComboBox:disabled,QDoubleSpinBox:disabled,QLineEdit:disabled{background:#202125;color:#80838d;border-color:#2c2d33}
QComboBox,QLineEdit,QDoubleSpinBox,QListWidget,QTextBrowser{background:#111216;border:1px solid #464953;border-radius:10px;padding:10px 13px;min-height:22px;selection-background-color:#a92730;selection-color:white}
QTextBrowser{background:#191a1e;border-color:#2b2c31;padding:15px}
QComboBox{combobox-popup:0;padding-right:36px;font-weight:600}
QComboBox::drop-down{width:34px;border:0}
QComboBox::down-arrow,QDoubleSpinBox::down-arrow{image:url("@art/down.svg");width:16px;height:12px}
QDoubleSpinBox::up-arrow{image:url("@art/up.svg");width:14px;height:10px}
QDoubleSpinBox::down-button,QDoubleSpinBox::up-button{width:25px;border:0;background:#303238;border-radius:5px}
QDoubleSpinBox::down-button:hover,QDoubleSpinBox::up-button:hover{background:#50535b}
QComboBox:hover,QLineEdit:hover,QDoubleSpinBox:hover{border-color:#9295a2}
QComboBox:focus,QComboBox:on,QLineEdit:focus,QDoubleSpinBox:focus{border-color:#ff666b}
QFrame#choices{background:#22242a;border:0;padding:0}
QComboBox QAbstractItemView{background:#22242a;border:1px solid #51535e;outline:0;selection-background-color:#51242a;selection-color:#fff;padding:3px}
QComboBox QAbstractItemView::item{border-radius:6px;min-height:35px;padding:4px 10px}
QComboBox QAbstractItemView::item:hover{background:#3a3b43}
QComboBox QAbstractItemView::item:selected{background:#652930;color:white}
QSlider::groove:horizontal{height:6px;border-radius:3px;background:#434650}
QSlider::sub-page:horizontal{background:#fa484d;border-radius:3px}
QSlider::handle:horizontal{background:#fff;width:16px;border-radius:8px;margin:-5px 0}
QSlider::handle:horizontal:hover,QSlider::handle:horizontal:focus{background:#ffa2a5}
QProgressBar{border:0;background:#343840;border-radius:5px;max-height:10px}
QProgressBar::chunk{background:#ff484e;border-radius:5px}
QScrollBar{background:#141519;border:none}
QScrollBar:vertical{width:12px}
QScrollBar:horizontal{height:12px}
QScrollBar::handle{background:#545762;border-radius:5px;min-height:38px;min-width:38px}
QScrollBar::handle:hover{background:#818592}
QScrollBar::add-line,QScrollBar::sub-line{width:0;height:0}
QScrollBar::add-page,QScrollBar::sub-page{background:transparent}
QCheckBox{spacing:11px;padding:7px 4px;border:1px solid transparent;border-radius:9px;font-weight:600}
QCheckBox:hover{background:#303138}
QCheckBox:disabled{color:#80838d}
QCheckBox::indicator{width:44px;height:25px}
QCheckBox::indicator:unchecked{image:url("@art/off.svg")}
QCheckBox::indicator:checked{image:url("@art/on.svg")}
QCheckBox::indicator:disabled:checked{image:url("@art/on-disabled.svg")}
QCheckBox::indicator:disabled:unchecked{image:url("@art/off-disabled.svg")}
QToolTip{color:white;background:#2c2e34;border:1px solid #494b54;border-radius:6px;padding:7px}
QDialog,QMessageBox,QInputDialog,QMenu{background:#1a1b20}
QTabBar::tab{padding:10px 14px;background:#1a1b20;color:#b4b6c0}
QTabBar::tab:selected{border-bottom:2px solid #ff484e;color:white}
""".replace("@art", ART.as_posix())


class Switch(W.QCheckBox):
    def __init__(self, title):
        super().__init__(title)
        self.setCursor(C.Qt.PointingHandCursor)
        self.setMinimumHeight(42)

    def hitButton(self, pos):
        return self.rect().contains(pos)


class Selector(W.QComboBox):
    def __init__(self):
        super().__init__()
        self.setView(W.QListView())
        popup = self.view().parentWidget()
        popup.setObjectName("choices")
        popup.setAttribute(C.Qt.WA_StyledBackground, True)
        popup.layout().setContentsMargins(0, 0, 0, 0)
        self.view().setTextElideMode(C.Qt.ElideMiddle)
        self.setMaxVisibleItems(8)
        self.setCursor(C.Qt.PointingHandCursor)
        self.setFocusPolicy(C.Qt.StrongFocus)
        self.currentTextChanged.connect(self.setToolTip)
        self.view().setMouseTracking(True)
        self.view().entered.connect(lambda index: self.view().setToolTip(index.data()))

    def paintEvent(self, event):
        style = W.QStylePainter(self)
        opt = W.QStyleOptionComboBox()
        self.initStyleOption(opt)
        style.drawComplexControl(W.QStyle.CC_ComboBox, opt)
        opt.currentText = opt.fontMetrics.elidedText(
            opt.currentText or self.placeholderText(),
            C.Qt.ElideMiddle,
            max(0, self.width() - 55),
        )
        style.drawControl(W.QStyle.CE_ComboBoxLabel, opt)
        style.end()

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()

    def showPopup(self):
        screen = self.screen().availableGeometry()
        width = max(self.width(), self.view().sizeHintForColumn(0) + 50)
        self.view().setMinimumWidth(min(width, screen.width() - 40))
        super().showPopup()


class SportCard(W.QAbstractButton):
    """Адаптивное кадрирование одной из трёх фотографий. Фокус и выбор независимы."""

    def __init__(self, name, index, photo):
        super().__init__()
        self.setText(name)
        self.setAccessibleName(name)
        self.setCheckable(True)
        self.setFocusPolicy(C.Qt.StrongFocus)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        self.setCursor(C.Qt.PointingHandCursor)
        width = photo.width() // 3
        self.image = photo.copy(index * width, 0, width, photo.height())
        self.zoom = 0.0
        self.animation = C.QVariantAnimation(self)
        self.animation.setDuration(170)
        self.animation.valueChanged.connect(self.animate)

    def sizeHint(self):
        return C.QSize(155, 255)

    def animate(self, value):
        self.zoom = value
        self.update()

    def event(self, e):
        if e.type() in (C.QEvent.Enter, C.QEvent.Leave) and hasattr(self, "animation"):
            self.animation.stop()
            self.animation.setStartValue(self.zoom)
            self.animation.setEndValue(0.04 if e.type() == C.QEvent.Enter else 0.0)
            self.animation.start()
        return super().event(e)

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHints(G.QPainter.Antialiasing | G.QPainter.SmoothPixmapTransform)
        area = C.QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        path = G.QPainterPath()
        path.addRoundedRect(area, 18, 18)
        p.setClipPath(path)
        p.fillPath(path, G.QColor("#202127"))
        w, h = self.width(), self.height()
        scale = max(w / max(1, self.image.width()), h / max(1, self.image.height())) * (
            1 + self.zoom
        )
        sw, sh = w / scale, h / scale
        p.drawPixmap(
            C.QRectF(self.rect()),
            self.image,
            C.QRectF(
                (self.image.width() - sw) / 2, (self.image.height() - sh) * 0.09, sw, sh
            ),
        )
        shade = G.QLinearGradient(0, 0, 0, h)
        shade.setColorAt(0, G.QColor(0, 0, 0, 0))
        shade.setColorAt(0.46, G.QColor(0, 0, 0, 10))
        shade.setColorAt(1, G.QColor(5, 5, 8, 245))
        p.fillPath(path, shade)
        p.setClipping(False)
        selected = self.isChecked()
        p.setPen(
            G.QPen(
                G.QColor(
                    "#ff454a"
                    if selected
                    else ("#f0f0f0" if self.underMouse() else "#36373e")
                ),
                3 if selected else 1,
            )
        )
        p.drawPath(path)
        if self.hasFocus():
            p.setPen(G.QPen(G.QColor("white"), 2, C.Qt.DotLine))
            p.drawRoundedRect(area.adjusted(5, 5, -5, -5), 14, 14)
        p.setBrush(G.QColor("#ed343a" if selected else "#990c0c0d"))
        p.setPen(G.QPen(G.QColor("#ff5357" if selected else "#b1b1b1"), 1.5))
        p.drawEllipse(C.QPoint(w - 30, 29), 12, 12)
        if selected:
            p.setPen(G.QPen(G.QColor("white"), 2.4, C.Qt.SolidLine, C.Qt.RoundCap))
            p.drawPolyline(
                [C.QPoint(w - 35, 29), C.QPoint(w - 31, 33), C.QPoint(w - 24, 25)]
            )
        font = G.QFont("Manrope")
        font.setWeight(G.QFont.ExtraBold)
        for size in range(28, 11, -1):
            font.setPixelSize(size)
            if G.QFontMetrics(font).horizontalAdvance(self.text()) < w - 32:
                break
        p.setFont(font)
        p.setPen(G.QColor("white"))
        p.drawText(17, h - 23, self.text())
        p.end()


SPORT_INDEX = {"Бокс": 0, "Фитнес": 1, "Калистеника": 2}


def sport_intro(cfg):
    """Фрагмент карточки выбранного направления и инструкция к съёмке."""
    panel, l = box("card", True, 14, 18)
    photo = G.QPixmap(str(ART / "sports.jpg"))
    width = photo.width() // 3
    src = photo.copy(SPORT_INDEX.get(cfg.sport, 0) * width, 40, width, width)
    avatar = G.QPixmap(180, 180)
    avatar.fill(C.Qt.transparent)
    qp = G.QPainter(avatar)
    qp.setRenderHints(G.QPainter.Antialiasing | G.QPainter.SmoothPixmapTransform)
    path = G.QPainterPath()
    path.addRoundedRect(C.QRectF(avatar.rect()), 22, 22)
    qp.setClipPath(path)
    qp.drawPixmap(avatar.rect(), src)
    qp.end()
    avatar.setDevicePixelRatio(2)
    picture = label("")
    picture.setPixmap(avatar)
    l.addWidget(picture)
    text, d = box("", False, 0, 6)
    d.addWidget(label(cfg.sport.upper(), "tag"))
    d.addWidget(label(cfg.name, "h2", True))
    d.addWidget(label(cfg.view, "muted", True))
    l.addWidget(text, 1)
    return panel


def sport_cards(names, selected, on_change):
    panel, l = box("", True, 0, 14)
    group = W.QButtonGroup(panel)
    photo = G.QPixmap(str(ART / "sports.jpg"))
    for name in names:
        card = SportCard(
            name,
            SPORT_INDEX.get(name, 0),
            photo,
        )
        group.addButton(card)
        card.setChecked(name == selected)
        l.addWidget(card, 1)
    group.buttonClicked.connect(lambda b: on_change(b.text()))
    return panel


def box(style="card", horizontal=False, pad=20, gap=12):
    w = W.QFrame()
    w.setObjectName(style)
    l = (W.QHBoxLayout if horizontal else W.QVBoxLayout)(w)
    l.setContentsMargins(pad, pad, pad, pad)
    l.setSpacing(gap)
    return w, l


def row(*items):
    w, l = box("", True, 0)
    for it in items:
        if it is None:
            l.addStretch()
        elif isinstance(it, tuple):
            l.addWidget(*it)
        elif isinstance(it, str):
            l.addWidget(label(it))
        else:
            l.addWidget(it)
    return w


def label(text, style="", wrap=False):
    w = W.QLabel(text)
    w.setTextFormat(C.Qt.PlainText)
    w.setObjectName(style)
    w.setWordWrap(wrap)
    if wrap:
        w.setMinimumWidth(80)
        w.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
    return w


def button(text, slot, style=""):
    w = W.QPushButton(text)
    w.setObjectName(style)
    w.setCursor(C.Qt.PointingHandCursor)
    w.clicked.connect(lambda _: slot())
    return w


def combo(items=()):
    w = Selector()
    w.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
    w.setMinimumContentsLength(5)
    w.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
    for entry in items:
        if isinstance(entry, tuple):
            w.addItem(*entry)
        else:
            w.addItem(entry)
    return w


class Job(C.QThread):
    success = C.Signal(object)
    fail = C.Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            obj = self.fn()
        except InterruptedError:
            self.fail.emit("Расчёт остановлен.")
        except Exception as exc:
            traceback.print_exc()
            self.fail.emit(
                str(exc) or "Не удалось выполнить операцию. Проверьте входные данные."
            )
        else:
            self.success.emit(obj)


def svg(name, size):
    w = QSvgWidget(str(ART / (name + ".svg")))
    w.setFixedSize(*size)
    return w


def clear(layout):
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().hide()
            item.widget().deleteLater()
