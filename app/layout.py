"""Reparto responsivo de las páginas con tres columnas (herramientas | visor | lista).

El visor siempre se lleva el espacio sobrante. Los paneles de los lados tienen un ancho proporcional a la
ventana, con un mínimo y un máximo, y se pueden plegar con un botón para ver el modelo a pantalla completa.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, QEvent, QTimer, Qt
from PySide6.QtWidgets import QApplication, QPushButton, QSplitter, QWidget


class SplitFitter(QObject):
    """Ajusta un QSplitter de 3 columnas al ancho disponible (la primera vez y al cambiar mucho el tamaño)."""

    def __init__(self, split: QSplitter, left=(0.21, 320, 400), right=(0.18, 270, 340)):
        super().__init__(split)
        self.split, self.left, self.right = split, left, right
        self._w = 0
        self.hidden = {0: False, 2: False}
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.installEventFilter(self)

    @staticmethod
    def _px(w: int, spec) -> int:
        frac, lo, hi = spec
        return int(max(lo, min(hi, w * frac)))

    def fit(self):
        w = self.split.width()
        if w < 200:
            return
        self._w = w
        lw = 0 if self.hidden[0] else self._px(w, self.left)
        rw = 0 if self.hidden[2] else self._px(w, self.right)
        self.split.setSizes([lw, max(300, w - lw - rw), rw])

    def toggle(self, idx: int) -> bool:
        """Pliega o despliega el panel 0 (izquierda) o 2 (derecha). Devuelve si quedó visible."""
        self.hidden[idx] = not self.hidden[idx]
        self.split.widget(idx).setVisible(not self.hidden[idx])
        QTimer.singleShot(0, self.fit)
        return not self.hidden[idx]

    def eventFilter(self, obj, ev):  # noqa: N802
        if ev.type() in (QEvent.Resize, QEvent.Show) and abs(self.split.width() - self._w) > 120:
            QTimer.singleShot(0, self.fit)
        return False


def pane_toggle(fitter: SplitFitter, idx: int, shown: str, hidden: str, tip: str) -> QPushButton:
    """Botón pequeño para plegar un panel lateral."""
    b = QPushButton(shown)
    b.setObjectName("ghost")
    b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)

    def click():
        b.setText(shown if fitter.toggle(idx) else hidden)

    b.clicked.connect(click)
    return b


def fit_window(w: QWidget) -> None:
    """Tamaño inicial: cabe en la pantalla (1920×1080 incluida); en pantallas de 1920 o menos, maximizada."""
    scr = (w.screen() or QApplication.primaryScreen()).availableGeometry()
    if scr.width() <= 1920 or scr.height() <= 1080:
        w.setGeometry(scr)
        w.setWindowState(w.windowState() | Qt.WindowMaximized)
    else:
        w.resize(min(1680, scr.width() - 80), min(1000, scr.height() - 80))
