"""Pantalla de requisitos: chequeo del PC y descarga de componentes."""
from __future__ import annotations

import threading

import httpx
from PySide6.QtCore import QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from . import components as comps
from .downloads import DownloadManager, human
from .theme import palette

ICON = {"ok": "✔", "warn": "!", "fail": "✖"}


class RequirementsPage(QWidget):
    continue_clicked = Signal()
    open_downloads = Signal()

    def __init__(self, mgr: DownloadManager, settings: QSettings, theme_getter):
        super().__init__()
        self.mgr = mgr
        self.settings = settings
        self.theme = theme_getter
        self.checks: list[comps.Check] | None = None
        self._checks_ready = False
        self._sizes_ready = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(36, 28, 36, 28)
        lay.setSpacing(14)

        title = QLabel("Requisitos y descargas")
        title.setObjectName("title")
        lay.addWidget(title)
        sub = QLabel("Revisa tu PC y elige qué modelos descargar. Puedes ir al estudio en cualquier momento: "
                     "las descargas siguen en segundo plano (botón ⬇︎ arriba a la derecha).")
        sub.setObjectName("subtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        # ---- Tu PC
        sec = QLabel("Tu PC")
        sec.setObjectName("section")
        lay.addWidget(sec)
        self.checks_card = QFrame()
        self.checks_card.setObjectName("card")
        self.checks_grid = QGridLayout(self.checks_card)
        self.checks_grid.setContentsMargins(16, 12, 16, 12)
        self.checks_grid.setHorizontalSpacing(14)
        self.checks_grid.addWidget(QLabel("Analizando tu PC…"), 0, 0)
        lay.addWidget(self.checks_card)
        recheck = QPushButton("Volver a revisar")
        recheck.clicked.connect(self.run_checks)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(recheck)
        lay.addLayout(row)

        # ---- Componentes
        sec2 = QLabel("Componentes para descargar")
        sec2.setObjectName("section")
        lay.addWidget(sec2)
        self.table = QTableWidget(len(comps.CATALOG), 5)
        self.table.setHorizontalHeaderLabels(["", "Componente", "Se usa para", "Tamaño", "Estado"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setFocusPolicy(Qt.NoFocus)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        for c, w in ((2, 170), (3, 100), (4, 170)):
            hh.setSectionResizeMode(c, QHeaderView.Fixed)
            self.table.setColumnWidth(c, w)
        self.table.setMinimumHeight(56 * len(comps.CATALOG) + 40)
        self.boxes: dict[str, QCheckBox] = {}
        saved = set((settings.value("selected_components", "") or "").split(","))
        for i, c in enumerate(comps.CATALOG):
            cb = QCheckBox()
            cb.setChecked(c.id in saved if saved != {""} else c.recommended)
            cb.stateChanged.connect(self._update_totals)
            holder = QWidget()
            hl = QHBoxLayout(holder)
            hl.setContentsMargins(10, 0, 4, 0)
            hl.addWidget(cb)
            self.table.setCellWidget(i, 0, holder)
            self.boxes[c.id] = cb
            name = QTableWidgetItem(f"{c.name}\n{c.description}")
            name.setToolTip(c.description)
            self.table.setItem(i, 1, name)
            self.table.setItem(i, 2, QTableWidgetItem(c.needed_for))
            self.table.setItem(i, 3, QTableWidgetItem("~" + human(c.size)))
            self.table.setItem(i, 4, QTableWidgetItem("…"))
            self.table.setRowHeight(i, 56)
        lay.addWidget(self.table)

        tok_row = QHBoxLayout()
        tok_lbl = QLabel("Token de Hugging Face (sólo para Stable Fast 3D):")
        tok_lbl.setObjectName("muted")
        self.token = QLineEdit(settings.value("hf_token", ""))
        self.token.setEchoMode(QLineEdit.Password)
        self.token.setPlaceholderText("hf_…  (opcional)")
        self.token.editingFinished.connect(lambda: settings.setValue("hf_token", self.token.text().strip()))
        tok_link = QPushButton("Obtener token")
        tok_link.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://huggingface.co/settings/tokens")))
        tok_row.addWidget(tok_lbl)
        tok_row.addWidget(self.token, 1)
        tok_row.addWidget(tok_link)
        lay.addLayout(tok_row)

        # ---- Pie
        foot = QFrame()
        foot.setObjectName("card")
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(16, 12, 16, 12)
        self.totals = QLabel()
        self.totals.setStyleSheet("font-size:11pt;")
        fl.addWidget(self.totals, 1)
        self.btn_dl = QPushButton("⬇︎  Descargar seleccionados")
        self.btn_dl.setObjectName("primary")
        self.btn_dl.clicked.connect(self.download_selected)
        btn_go = QPushButton("Continuar al estudio  →")
        btn_go.clicked.connect(self.continue_clicked.emit)
        fl.addWidget(self.btn_dl)
        fl.addWidget(btn_go)
        lay.addWidget(foot)
        lay.addStretch(1)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(500)
        self.run_checks()
        self.resolve_sizes()

    # ------------------------------------------------------------ fondo
    def run_checks(self):
        self._checks_ready = False

        def work():
            self.checks = comps.system_checks()
            self._checks_ready = True

        threading.Thread(target=work, daemon=True).start()

    def resolve_sizes(self):
        def work():
            token = self.settings.value("hf_token", "") or ""
            with httpx.Client(follow_redirects=True) as client:
                for c in comps.CATALOG:
                    if c.kind != "env":
                        comps.resolve(c, client, token if c.gated else "")
            self._sizes_ready = True

        threading.Thread(target=work, daemon=True).start()

    def _tick(self):
        if self._checks_ready:
            self._checks_ready = False
            self._render_checks()
        if self._sizes_ready:
            self._sizes_ready = False
            for i, c in enumerate(comps.CATALOG):
                item = self.table.item(i, 3)
                item.setText(human(c.size) if not c.size_error else "~" + human(c.size))
                item.setToolTip(c.size_error)
        if self.isVisible():
            self._render_status()
            self._update_totals()

    def _render_checks(self):
        p = palette(self.theme())
        color = {"ok": p["ok"], "warn": p["warn"], "fail": p["err"]}
        while self.checks_grid.count():
            w = self.checks_grid.takeAt(0).widget()
            if w:
                w.deleteLater()
        for r, ch in enumerate(self.checks or []):
            ic = QLabel(ICON[ch.status])
            ic.setStyleSheet(f"color:{color[ch.status]}; font-size:14pt; font-weight:700;")
            ic.setFixedWidth(22)
            nm = QLabel(ch.name)
            nm.setStyleSheet("font-weight:600;")
            dt = QLabel(ch.detail)
            dt.setObjectName("muted")
            dt.setWordWrap(True)
            self.checks_grid.addWidget(ic, r, 0)
            self.checks_grid.addWidget(nm, r, 1)
            self.checks_grid.addWidget(dt, r, 2)
            if ch.link and ch.status != "ok":
                b = QPushButton(ch.link_label)
                b.clicked.connect(lambda _=False, u=ch.link: QDesktopServices.openUrl(QUrl(u)))
                self.checks_grid.addWidget(b, r, 3)
        self.checks_grid.setColumnStretch(2, 1)

    def _render_status(self):
        p = palette(self.theme())
        for i, c in enumerate(comps.CATALOG):
            t = self.mgr.tasks.get(c.id)
            if c.installed() and (not t or t.status == "completado"):
                text, col = "✔ Instalado", p["ok"]
            elif t and t.active:
                text, col = f"{t.status.capitalize()} {t.progress * 100:.0f}%", p["accent"]
            elif t and t.status == "error":
                text, col = "✖ Error", p["err"]
            elif t and t.status == "pausado":
                text, col = f"⏸ Pausado {t.progress * 100:.0f}%", p["warn"]
            else:
                text, col = "Pendiente", p["muted"]
            item = self.table.item(i, 4)
            if item.text() != text:
                item.setText(text)
                item.setForeground(QColor(col))
                item.setToolTip(t.message if t else "")

    def _update_totals(self):
        sel = [c for c in comps.CATALOG if self.boxes[c.id].isChecked() and not c.installed()]
        need = sum(c.size for c in sel)
        free = comps.free_disk_bytes()
        p = palette(self.theme())
        warn = f"  <span style='color:{p['err']}'>¡No alcanza el espacio!</span>" if need > free else ""
        self.totals.setText(f"Por descargar: <b>{human(need)}</b> ({len(sel)} componentes) · "
                            f"Libre en disco: <b>{human(free)}</b>{warn}")
        self.btn_dl.setEnabled(bool(sel))
        self.settings.setValue("selected_components",
                               ",".join(c.id for c in comps.CATALOG if self.boxes[c.id].isChecked()))

    def download_selected(self):
        self.settings.setValue("hf_token", self.token.text().strip())
        for c in comps.CATALOG:
            if self.boxes[c.id].isChecked() and not c.installed():
                self.mgr.enqueue(c)
        self.open_downloads.emit()

    def missing_essentials(self) -> bool:
        return not all(comps.by_id(i).installed() for i in ("env", "hy21", "rembg"))
