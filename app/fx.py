"""Efectos visuales de la interfaz: tooltips modernos y brillo en botones principales.

Tooltip: cualquier widget con la propiedad "crono_tip" (dict con title/what/when/tip)
muestra una tarjeta flotante con degradado, que aparece con fundido y se ajusta a la pantalla.
"""
from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPoint, QPropertyAnimation, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QGraphicsDropShadowEffect, QLabel, QVBoxLayout, QWidget

TIP_PROP = "crono_tip"


def set_tip(widget: QWidget, title: str, what: str, when: str = "", tip: str = "") -> None:
    widget.setProperty(TIP_PROP, {"title": title, "what": what, "when": when, "tip": tip})
    widget.setToolTip("")  # el tooltip nativo no se usa


class FancyTip(QWidget):
    WIDTH = 330

    def __init__(self):
        super().__init__(None, Qt.ToolTip | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.colors = {"panel": "#0e0c1f", "text": "#f1eeff", "muted": "#8b84bd",
                       "accent": "#00e5ff", "accent2": "#b026ff"}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 15)
        lay.setSpacing(6)
        self.kicker = QLabel()
        self.title = QLabel()
        self.what = QLabel()
        self.when = QLabel()
        self.tip = QLabel()
        lay.setSizeConstraint(QVBoxLayout.SetFixedSize)
        for lb in (self.kicker, self.title, self.what, self.when, self.tip):
            lb.setWordWrap(True)
            lb.setFixedWidth(self.WIDTH - 36)
            lb.setTextFormat(Qt.RichText)
            lb.setAttribute(Qt.WA_TranslucentBackground)
            lay.addWidget(lb)
        self.anim = QPropertyAnimation(self, b"windowOpacity", self)
        self.anim.setDuration(170)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        self.slide = QPropertyAnimation(self, b"pos", self)
        self.slide.setDuration(200)
        self.slide.setEasingCurve(QEasingCurve.OutCubic)
        self.target: QWidget | None = None

    def set_colors(self, p: dict) -> None:
        self.colors = {k: p[k] for k in ("panel", "text", "muted", "accent", "accent2")}
        self.update()

    def show_for(self, widget: QWidget, data: dict) -> None:
        c = self.colors
        self.target = widget
        self.kicker.setText(f"<span style='color:{c['accent']}; font-size:7.5pt; font-weight:700;"
                            f" letter-spacing:2px'>AYUDA</span>")
        self.title.setText(f"<span style='font-size:11.5pt; font-weight:600; color:{c['text']}'>"
                           f"{data['title']}</span>")
        self.what.setText(f"<span style='color:{c['text']}'>{data['what']}</span>")
        self.when.setVisible(bool(data.get("when")))
        self.when.setText(f"<span style='color:{c['accent']}; font-weight:600'>Cuándo usarlo</span><br>"
                          f"<span style='color:{c['muted']}'>{data.get('when', '')}</span>")
        self.tip.setVisible(bool(data.get("tip")))
        self.tip.setText(f"<span style='color:{c['accent2']}; font-weight:600'>Consejo</span><br>"
                         f"<span style='color:{c['muted']}'>{data.get('tip', '')}</span>")
        self.adjustSize()

        pos = QCursor.pos() + QPoint(16, 20)
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        if pos.x() + self.width() > area.right():
            pos.setX(QCursor.pos().x() - self.width() - 12)
        if pos.y() + self.height() > area.bottom():
            pos.setY(QCursor.pos().y() - self.height() - 12)
        self.anim.stop()
        self.slide.stop()
        self.setWindowOpacity(0.0)
        self.move(pos + QPoint(0, 8))
        self.show()
        self.raise_()
        self.anim.setStartValue(0.0)
        self.anim.setEndValue(1.0)
        self.slide.setStartValue(pos + QPoint(0, 8))
        self.slide.setEndValue(pos)
        self.anim.start()
        self.slide.start()

    def hide_tip(self) -> None:
        self.target = None
        self.anim.stop()
        self.slide.stop()
        self.hide()

    def paintEvent(self, _e):
        c = self.colors
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(r, 14, 14)
        bg = QColor(c["panel"])
        bg.setAlpha(245)
        p.fillPath(path, bg)
        # Brillo suave arriba.
        glow = QLinearGradient(r.topLeft(), r.bottomLeft())
        top = QColor(c["accent2"])
        top.setAlpha(40)
        glow.setColorAt(0, top)
        glow.setColorAt(0.45, QColor(0, 0, 0, 0))
        p.fillPath(path, glow)
        border = QLinearGradient(r.topLeft(), r.topRight())
        border.setColorAt(0, QColor(c["accent"]))
        border.setColorAt(1, QColor(c["accent2"]))
        p.setPen(QPen(border, 1.2))
        p.drawPath(path)
        # Barra de acento a la izquierda.
        bar = QLinearGradient(r.topLeft(), r.bottomLeft())
        bar.setColorAt(0, QColor(c["accent"]))
        bar.setColorAt(1, QColor(c["accent2"]))
        p.setPen(Qt.NoPen)
        p.setBrush(bar)
        p.drawRoundedRect(QRectF(r.left() + 6, r.top() + 16, 3, r.height() - 32), 1.5, 1.5)


class TipFilter(QObject):
    """Intercepta los eventos de tooltip de toda la app."""

    def __init__(self, app: QApplication):
        super().__init__(app)
        self.card = FancyTip()
        self.hide_timer = QTimer(self)
        self.hide_timer.setSingleShot(True)
        self.hide_timer.timeout.connect(self._maybe_hide)
        app.installEventFilter(self)

    @staticmethod
    def _tip_of(obj) -> tuple[QWidget, dict] | None:
        w = obj
        while isinstance(w, QWidget):
            data = w.property(TIP_PROP)
            if data:
                return w, data
            w = w.parentWidget()
        return None

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.ToolTip and isinstance(obj, QWidget):
            found = self._tip_of(obj)
            if found:
                if self.card.target is not found[0] or not self.card.isVisible():
                    self.card.show_for(*found)
                return True
        elif t in (QEvent.Leave, QEvent.MouseButtonPress, QEvent.Wheel, QEvent.KeyPress, QEvent.Hide,
                   QEvent.WindowDeactivate):
            if self.card.isVisible():
                self.hide_timer.start(60)
        return False

    def _maybe_hide(self):
        target = self.card.target
        if target is None:
            self.card.hide_tip()
            return
        try:
            inside = target.isVisible() and target.rect().contains(target.mapFromGlobal(QCursor.pos()))
        except RuntimeError:  # el widget ya no existe
            inside = False
        if not inside or QApplication.mouseButtons() != Qt.NoButton:
            self.card.hide_tip()


class GlowFilter(QObject):
    """Brillo de color detrás de un botón que se intensifica al pasar el mouse."""

    def __init__(self, button: QWidget, color: str):
        super().__init__(button)
        self.fx = QGraphicsDropShadowEffect(button)
        self.fx.setOffset(0, 4)
        self.fx.setBlurRadius(18)
        self.set_color(color)
        button.setGraphicsEffect(self.fx)
        self.anim = QPropertyAnimation(self.fx, b"blurRadius", self)
        self.anim.setDuration(220)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        button.installEventFilter(self)

    def set_color(self, color: str, alpha: int = 150) -> None:
        c = QColor(color)
        c.setAlpha(alpha)
        self.fx.setColor(c)

    def eventFilter(self, obj, ev):
        if ev.type() in (QEvent.Enter, QEvent.Leave):
            self.anim.stop()
            self.anim.setStartValue(self.fx.blurRadius())
            self.anim.setEndValue(38 if ev.type() == QEvent.Enter else 18)
            self.anim.start()
        return False
