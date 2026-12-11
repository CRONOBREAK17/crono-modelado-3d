"""Paleta del VTuber 2D: tono de piel, color de pelo, rayitos, ojos, cejas y ropa.

El cambio se hace en el visor (vtuber2d.html, vt.setLook) sin volver a usar la IA: cada capa trae un mapa
de zonas (piel, pelo, ropa) y el color nuevo conserva las sombras y brillos del dibujo. «None» en un campo
significa «el color original».
"""
from __future__ import annotations

import random

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget,
)

SKIN = ["#fde3d3", "#f6cfb6", "#eab796", "#d9a07a", "#c4865e", "#a86a45", "#8a5234", "#633a24"]
HAIR = ["#14121a", "#3b2a22", "#6b4226", "#9a5b2e", "#c98a4a", "#e8c46a", "#f3e2b3", "#e9e6ee",
        "#9a9aa6", "#b8322e", "#e0407a", "#f2a3c0", "#7a3fd0", "#3a6fe0", "#3aa0ff", "#2fa86a"]
EYES = ["#5a3a22", "#8a5a2a", "#c08a3a", "#3a7ad0", "#2fa0c0", "#3a9a5a", "#7a5ad0", "#d04a6a", "#c03030",
        "#808a99"]
CLOTH = ["#f5f5f7", "#1c1c22", "#5a5a66", "#c0304a", "#e0607a", "#f2a3c0", "#e08a3a", "#f0d04a", "#4aa05a",
         "#2a8a8a", "#2a4a8a", "#5a8ae0", "#7a4ad0", "#b07ae0", "#6b4226", "#c8a878"]
STREAK = ["#3aa0ff", "#e0407a", "#7a3fd0", "#2fa86a", "#e8c46a", "#f3e2b3", "#b8322e", "#e9e6ee"]
DEFAULT = dict(skin=None, hair=None, cloth=None, eyes=None, brows=None, streaks=False, streakColor="#3aa0ff",
               streakAmount=0.25)


class Swatches(QWidget):
    """Fila de colores: «Original», los colores y «…» para elegir cualquiera."""

    picked = Signal(object)  # str «#rrggbb» o None (original)

    def __init__(self, colors: list[str], allow_original: bool = True, per_row: int = 10):
        super().__init__()
        self.buttons: dict[str, QPushButton] = {}
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        items = ([None] if allow_original else []) + colors + ["custom"]
        for i, c in enumerate(items):
            b = QPushButton()
            b.setFixedSize(22, 20)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            if c is None:
                b.setText("↺")
                b.setToolTip("Color original")
                b.setStyleSheet(self._style("transparent"))
                b.clicked.connect(lambda _=False: self._emit(None))
            elif c == "custom":
                b.setText("…")
                b.setToolTip("Elegir otro color")
                b.setStyleSheet(self._style("transparent"))
                b.clicked.connect(self._custom)
            else:
                b.setToolTip(c)
                b.setStyleSheet(self._style(c))
                b.clicked.connect(lambda _=False, c=c: self._emit(c))
            self.buttons[str(c)] = b
            grid.addWidget(b, i // per_row, i % per_row)
        self.value: str | None = None

    @staticmethod
    def _style(color: str) -> str:
        return (f"QPushButton{{background:{color};border:1px solid rgba(255,255,255,0.18);border-radius:5px;"
                "padding:0;font-size:9pt;}QPushButton:checked{border:2px solid #ffffff;}")

    def _custom(self):
        c = QColorDialog.getColor(QColor(self.value or "#888888"), self, "Elige un color")
        if c.isValid():
            self._emit(c.name())
        else:
            self.set(self.value)

    def _emit(self, c):
        self.set(c)
        self.picked.emit(c)

    def set(self, c):
        self.value = c
        key = str(c) if (c is None or str(c) in self.buttons) else "custom"
        for k, b in self.buttons.items():
            b.setChecked(k == key)
        cb = self.buttons["custom"]
        cb.setStyleSheet(self._style(c if key == "custom" else "transparent"))


class LookPanel(QWidget):
    changed = Signal(dict)

    def __init__(self):
        super().__init__()
        self.look = dict(DEFAULT)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setObjectName("muted")
        self.note.hide()
        lay.addWidget(self.note)
        self.rows: dict[str, Swatches] = {}

        def row(title, key, colors):
            lb = QLabel(title)
            lb.setObjectName("muted")
            lay.addWidget(lb)
            s = Swatches(colors)
            s.picked.connect(lambda c, key=key: self._set(key, c))
            lay.addWidget(s)
            self.rows[key] = s
            return lb

        self.lb_skin = row("Tono de piel", "skin", SKIN)
        self.lb_hair = row("Color de pelo", "hair", HAIR)
        self.streaks = QCheckBox("Rayitos / mechas")
        self.streaks.toggled.connect(lambda v: self._set("streaks", v))
        lay.addWidget(self.streaks)
        self.streak_box = QWidget()
        sl = QVBoxLayout(self.streak_box)
        sl.setContentsMargins(14, 0, 0, 0)
        self.streak_colors = Swatches(STREAK, allow_original=False)
        self.streak_colors.picked.connect(lambda c: self._set("streakColor", c or "#3aa0ff"))
        sl.addWidget(self.streak_colors)
        amt = QHBoxLayout()
        amt.addWidget(QLabel("Pocos"))
        self.streak_amount = QSlider(Qt.Horizontal)
        self.streak_amount.setRange(5, 70)
        self.streak_amount.valueChanged.connect(lambda v: self._set("streakAmount", v / 100))
        amt.addWidget(self.streak_amount, 1)
        amt.addWidget(QLabel("Muchos"))
        sl.addLayout(amt)
        lay.addWidget(self.streak_box)
        row("Color de ojos", "eyes", EYES)
        self.brows_like_hair = QCheckBox("Cejas del color del pelo")
        self.brows_like_hair.toggled.connect(self._brows_toggle)
        lay.addWidget(self.brows_like_hair)
        self.lb_brows = row("Color de cejas", "brows", HAIR)
        self.lb_cloth = row("Color de ropa", "cloth", CLOTH)
        btns = QHBoxLayout()
        rnd = QPushButton("🎲 Aleatorio")
        rnd.clicked.connect(self.randomize)
        reset = QPushButton("Original")
        reset.clicked.connect(lambda: self.set_look(dict(DEFAULT), emit=True))
        btns.addWidget(rnd)
        btns.addWidget(reset)
        lay.addLayout(btns)
        self.set_look(dict(DEFAULT))

    # --------------------------------------------------------------- estado
    def _set(self, key, value):
        self.look[key] = value
        if key == "streaks":
            self.streak_box.setVisible(bool(value))
        self.changed.emit(dict(self.look))

    def _brows_toggle(self, like_hair: bool):
        self.rows["brows"].setVisible(not like_hair)
        self.lb_brows.setVisible(not like_hair)
        if like_hair and self.look.get("brows") is not None:
            self._set("brows", None)  # None = siguen al pelo

    def set_look(self, look: dict, emit: bool = False):
        self.look = {**DEFAULT, **(look or {})}
        for k, s in self.rows.items():
            s.set(self.look.get(k))
        for w in (self.streaks, self.streak_amount, self.brows_like_hair):
            w.blockSignals(True)
        self.streaks.setChecked(bool(self.look["streaks"]))
        self.streak_amount.setValue(int(float(self.look["streakAmount"]) * 100))
        self.brows_like_hair.setChecked(self.look.get("brows") is None)
        for w in (self.streaks, self.streak_amount, self.brows_like_hair):
            w.blockSignals(False)
        self.streak_colors.set(self.look["streakColor"])
        self.streak_box.setVisible(bool(self.look["streaks"]))
        self.rows["brows"].setVisible(not self.brows_like_hair.isChecked())
        self.lb_brows.setVisible(not self.brows_like_hair.isChecked())
        if emit:
            self.changed.emit(dict(self.look))

    def set_zones(self, ok: bool):
        """Modelos creados antes de la paleta no traen zonas: sólo se pueden cambiar ojos y cejas."""
        for key in ("skin", "hair", "cloth"):
            self.rows[key].setEnabled(ok)
        self.streaks.setEnabled(ok)
        self.note.setVisible(not ok)
        self.note.setText("Este VTuber se creó antes de la paleta: aquí sólo cambian ojos y cejas. Para cambiar "
                          "piel, pelo, rayitos y ropa, vuelve a convertirlo («Subo una imagen» con la misma "
                          "imagen).")

    def randomize(self):
        r = random.Random()
        self.set_look(dict(skin=r.choice(SKIN), hair=r.choice(HAIR), eyes=r.choice(EYES), cloth=r.choice(CLOTH),
                           brows=None, streaks=r.random() < 0.4, streakColor=r.choice(STREAK),
                           streakAmount=round(r.uniform(0.12, 0.4), 2)), emit=True)
