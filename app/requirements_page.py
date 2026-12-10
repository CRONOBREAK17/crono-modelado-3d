"""Pantalla de requisitos: chequeo del PC y descarga de componentes."""
from __future__ import annotations

import os
import threading
from pathlib import Path

import httpx
from PySide6.QtCore import QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from . import components as comps
from . import paths
from .downloads import DownloadManager, human
from .theme import palette

ROW_H = 86
ICON = {"ok": "✔", "warn": "!", "fail": "✖"}

PROFILE_CHOICES = [
    ("Automático (según la VRAM de tu tarjeta)", "auto"),
    ("8 GB", "8"),
    ("12 GB (RTX 3060)", "12"),
    ("16 GB", "16"),
    ("24 GB o más (RTX 3090/4090/5090)", "24"),
]
PROFILE_INFO = {
    "cpu": "Sin GPU NVIDIA: la IA corre en la CPU (TripoSR, SD-Turbo).",
    "8": "Un modelo a la vez, textura con descarga a RAM, forma hasta 256.",
    "12": "Un modelo a la vez, textura con descarga a RAM, forma hasta 384, texturas hasta 8K por bloques.",
    "16": "Textura sin descarga a RAM (más rápida), forma 384 por defecto, horneado hasta 8K.",
    "24": "Modelos cargados juntos (sin esperas entre pasos), sin descarga a RAM, forma hasta 512, "
          "horneado 8K y escalado de texturas en bloques grandes.",
}


def open_folder(path: Path) -> None:
    """Abre la carpeta en el Explorador (la primera que exista hacia arriba)."""
    p = Path(path)
    if p.is_file():
        p = p.parent
    while not p.exists() and p.parent != p:
        p = p.parent
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))


class RequirementsPage(QWidget):
    continue_clicked = Signal()
    open_downloads = Signal()
    profile_changed = Signal()  # reiniciar el servidor
    relocate_models = Signal(str, bool)  # (carpeta nueva, mover los modelos que ya hay)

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
        # Colapsado al abrir: sólo el título con un resumen; se despliega con un clic.
        head = QHBoxLayout()
        self.checks_toggle = QPushButton("▸  Tu PC")
        self.checks_toggle.setObjectName("section")
        self.checks_toggle.setFlat(True)
        self.checks_toggle.setCursor(Qt.PointingHandCursor)
        self.checks_toggle.setToolTip("Mostrar u ocultar la revisión de tu PC")
        self.checks_toggle.clicked.connect(lambda: self._set_checks_open(not self.checks_card.isVisible()))
        self.checks_summary = QLabel("Analizando tu PC…")
        self.checks_summary.setObjectName("muted")
        head.addWidget(self.checks_toggle)
        head.addWidget(self.checks_summary)
        head.addStretch(1)
        self.btn_cuda = QPushButton("🔎  Verificar CUDA")
        self.btn_cuda.setToolTip("Revisa driver, CUDA Toolkit, compilador de Visual Studio y PyTorch, y dice qué "
                                 "falta para que el motor de IA use la GPU. Si falta CUDA, lo instala.")
        self.btn_cuda.clicked.connect(self.show_cuda_check)
        head.addWidget(self.btn_cuda)
        self.cuda_dialog = None
        self.btn_base = QPushButton("🧰  Instalar lo básico (sin modelos)…")
        self.btn_base.setObjectName("primary")
        self.btn_base.setToolTip("Revisa qué tiene esta PC y baja de internet Blender, el motor de IA y los "
                                 "programas que necesita (Git, Visual Studio C++, CUDA). No baja modelos.")
        self.btn_base.clicked.connect(self.show_base_setup)
        head.addWidget(self.btn_base)
        lay.addLayout(head)
        self.base_dialog = None
        self.checks_card = QFrame()
        self.checks_card.setObjectName("card")
        self.checks_grid = QGridLayout(self.checks_card)
        self.checks_grid.setContentsMargins(16, 12, 16, 12)
        self.checks_grid.setHorizontalSpacing(14)
        self.checks_grid.addWidget(QLabel("Analizando tu PC…"), 0, 0)
        lay.addWidget(self.checks_card)
        recheck = QPushButton("Volver a revisar")
        recheck.clicked.connect(self.run_checks)
        self.recheck_row = QWidget()
        row = QHBoxLayout(self.recheck_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)
        row.addWidget(recheck)
        lay.addWidget(self.recheck_row)
        self._set_checks_open(False)

        # ---- Carpeta de modelos y GPU
        sec3 = QLabel("Carpeta de modelos y GPU")
        sec3.setObjectName("section")
        lay.addWidget(sec3)
        card = QFrame()
        card.setObjectName("card")
        g = QGridLayout(card)
        g.setContentsMargins(16, 12, 16, 12)
        g.setHorizontalSpacing(10)
        lbl = QLabel("Carpeta de modelos")
        lbl.setStyleSheet("font-weight:600;")
        g.addWidget(lbl, 0, 0)
        self.models_path = QLabel()
        self.models_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.models_path.setWordWrap(True)
        g.addWidget(self.models_path, 0, 1)
        b_open = QPushButton("Abrir")
        b_open.clicked.connect(lambda: open_folder(paths.MODELS_DIR))
        self.btn_change_dir = QPushButton("Cambiar…")
        self.btn_change_dir.clicked.connect(self.change_models_dir)
        self.btn_reset_dir = QPushButton("Por defecto")
        self.btn_reset_dir.clicked.connect(lambda: self.change_models_dir(str(paths.DEFAULT_MODELS_DIR)))
        for col, b in enumerate((b_open, self.btn_change_dir, self.btn_reset_dir), start=2):
            g.addWidget(b, 0, col)
        self.models_hint = QLabel()
        self.models_hint.setObjectName("muted")
        self.models_hint.setWordWrap(True)
        g.addWidget(self.models_hint, 1, 1, 1, 4)

        lbl2 = QLabel("Perfil de GPU")
        lbl2.setStyleSheet("font-weight:600;")
        g.addWidget(lbl2, 2, 0)
        self.profile = QComboBox()
        for label, value in PROFILE_CHOICES:
            self.profile.addItem(label, value)
        cur = (paths.load_settings().get("vram_profile") or "auto")
        self.profile.setCurrentIndex(max(0, self.profile.findData(cur)))
        self.profile.currentIndexChanged.connect(self._profile_selected)
        g.addWidget(self.profile, 2, 1, 1, 4)
        self.profile_info = QLabel("Se ajusta solo: si cambias a una tarjeta de 24 GB, la app usa más VRAM sin tocar nada.")
        self.profile_info.setObjectName("muted")
        self.profile_info.setWordWrap(True)
        g.addWidget(self.profile_info, 3, 1, 1, 4)
        g.setColumnStretch(1, 1)
        lay.addWidget(card)
        self._render_models_dir()

        # ---- Componentes
        sec2 = QLabel("Componentes para descargar")
        sec2.setObjectName("section")
        lay.addWidget(sec2)
        # Lo ya descargado va al final y plegado (botón «Ya descargados» bajo la tabla).
        self.cat = sorted(comps.CATALOG, key=lambda c: c.installed())
        self.show_done = False
        self._visible_rows = -1
        self.table = QTableWidget(len(self.cat), 6)
        self.table.setHorizontalHeaderLabels(["", "Componente y ubicación", "Se usa para", "Tamaño", "Estado", ""])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setFocusPolicy(Qt.NoFocus)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        for c, w in ((2, 160), (3, 90), (4, 150), (5, 90)):
            hh.setSectionResizeMode(c, QHeaderView.Fixed)
            self.table.setColumnWidth(c, w)
        self.boxes: dict[str, QCheckBox] = {}
        saved = set((settings.value("selected_components", "") or "").split(","))
        for i, c in enumerate(self.cat):
            cb = QCheckBox()
            cb.setChecked(c.id in saved if saved != {""} else c.recommended)
            cb.stateChanged.connect(self._update_totals)
            holder = QWidget()
            hl = QHBoxLayout(holder)
            hl.setContentsMargins(10, 0, 4, 0)
            hl.addWidget(cb)
            self.table.setCellWidget(i, 0, holder)
            self.boxes[c.id] = cb
            self.table.setItem(i, 1, QTableWidgetItem())
            self.table.setItem(i, 2, QTableWidgetItem(c.needed_for))
            self.table.setItem(i, 3, QTableWidgetItem("~" + human(c.size)))
            self.table.setItem(i, 4, QTableWidgetItem("…"))
            ob = QPushButton("📁 Abrir")
            ob.setToolTip("Abrir la carpeta en el Explorador")
            ob.clicked.connect(lambda _=False, comp=c: open_folder(comp.location()))
            oh = QWidget()
            ol = QHBoxLayout(oh)
            ol.setContentsMargins(4, 8, 6, 8)
            ol.addWidget(ob)
            self.table.setCellWidget(i, 5, oh)
            self.table.setRowHeight(i, ROW_H)
        self._render_locations()
        lay.addWidget(self.table)
        self.done_toggle = QPushButton()
        self.done_toggle.setFlat(True)
        self.done_toggle.setCursor(Qt.PointingHandCursor)
        self.done_toggle.setStyleSheet("text-align:left; font-weight:600;")
        self.done_toggle.clicked.connect(self._toggle_done)
        lay.addWidget(self.done_toggle)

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
            for i, c in enumerate(self.cat):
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
        chs = self.checks or []
        bad = [c.name for c in chs if c.status == "fail"]
        warn = [c.name for c in chs if c.status == "warn"]
        ok = len(chs) - len(bad) - len(warn)
        parts = [f"<span style='color:{p['ok']}'>✔ {ok} bien</span>"]
        if warn:
            parts.append(f"<span style='color:{p['warn']}'>⚠ {', '.join(warn)}</span>")
        if bad:
            parts.append(f"<span style='color:{p['err']}'>✖ falta: {', '.join(bad)}</span>")
        self.checks_summary.setText(" · ".join(parts))

    def _set_checks_open(self, show: bool) -> None:
        self.checks_card.setVisible(show)
        self.recheck_row.setVisible(show)
        self.checks_toggle.setText(("▾" if show else "▸") + "  Tu PC")

    def _render_locations(self):
        self._loc_state = {}
        for i, c in enumerate(self.cat):
            self._set_location(i, c)

    def _set_location(self, i: int, c: comps.Component) -> None:
        done = c.installed()
        if self._loc_state.get(c.id) == done:
            return
        self._loc_state[c.id] = done
        loc = c.location()
        where = ("Descargado en" if done else "Se descargará en") if c.in_models_dir else \
            ("Instalado en" if done else "Se instalará en")
        item = self.table.item(i, 1)
        item.setText(f"{c.name}\n{c.description}\n📁 {where}: {loc}")
        item.setToolTip(f"{c.description}\n\n{where}:\n{loc}")

    def _render_models_dir(self):
        self.models_path.setText(str(paths.MODELS_DIR))
        fixed = paths.MODELS_FROM_ENV
        self.btn_change_dir.setEnabled(not fixed)
        self.btn_reset_dir.setEnabled(not fixed and paths.MODELS_DIR != paths.DEFAULT_MODELS_DIR)
        free = comps.free_disk_bytes(paths.MODELS_DIR)
        hint = (f"Aquí van los modelos de Hugging Face, U²-Net y Real-ESRGAN · {human(free)} libres en ese disco. "
                "Los entornos de IA (.venv) y Blender se quedan junto a la app.")
        if fixed:
            hint = "Fijada con la variable de entorno CRONO3D_MODELS (quítala para cambiarla desde aquí). " + hint
        problem = comps.models_dir_problem()
        if problem:
            hint = "⚠ " + problem
        self.models_hint.setText(hint)

    def set_health(self, h: dict) -> None:
        """Muestra el perfil de GPU que usa el servidor."""
        prof = h.get("profile") or {}
        if not prof:
            return
        how = "detectado" if prof.get("auto") else "elegido a mano"
        vram = prof.get("detected_vram_gb") or 0
        card = f" · tu tarjeta: {vram:g} GB" if vram else ""
        self.profile_info.setText(f"En uso: perfil {prof.get('label')} ({how}{card}). "
                                  + PROFILE_INFO.get(prof.get("id"), ""))

    def _profile_selected(self):
        value = self.profile.currentData()
        paths.save_setting("vram_profile", None if value == "auto" else value)
        self.profile_info.setText("Aplicando el perfil: reiniciando el servidor…")
        self.profile_changed.emit()

    def change_models_dir(self, new: str | None = None):
        if any(t.active for t in self.mgr.tasks.values()):
            QMessageBox.information(self, "Carpeta de modelos",
                                    "Hay descargas en curso. Espera a que terminen o páusalas antes de cambiar la carpeta.")
            return
        old = paths.MODELS_DIR
        if not new:
            new = QFileDialog.getExistingDirectory(self, "Elige la carpeta para los modelos de IA", str(old))
            if not new:
                return
        dest = Path(new).resolve()
        if dest == old.resolve():
            return
        if old.resolve() in dest.parents or dest in old.resolve().parents:
            QMessageBox.warning(self, "Carpeta de modelos",
                                "La carpeta nueva no puede estar dentro de la actual (ni al revés). Elige otra.")
            return
        try:
            dest.mkdir(parents=True, exist_ok=True)
            probe = dest / ".crono3d_write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except OSError as exc:
            QMessageBox.warning(self, "Carpeta de modelos", f"No puedo escribir en {dest}:\n{exc}")
            return
        used = comps.folder_size(old) if old.exists() else 0
        move = False
        if used > 0:
            box = QMessageBox(self)
            box.setWindowTitle("Carpeta de modelos")
            box.setIcon(QMessageBox.Question)
            box.setText(f"En la carpeta actual hay {human(used)} de modelos.\n\n{old}\n\n¿Qué hago con ellos?")
            same_drive = os.path.splitdrive(str(old.resolve()))[0].lower() == os.path.splitdrive(str(dest))[0].lower()
            box.setInformativeText("Moverlos es instantáneo en el mismo disco." if same_drive else
                                   "Están en otro disco: copiarlos puede tardar varios minutos.")
            b_move = box.addButton(f"Moverlos a la carpeta nueva", QMessageBox.AcceptRole)
            b_keep = box.addButton("Dejarlos donde están", QMessageBox.DestructiveRole)
            box.addButton("Cancelar", QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() not in (b_move, b_keep):
                return
            move = box.clickedButton() is b_move
            if move and not same_drive and comps.free_disk_bytes(dest) < used:
                QMessageBox.warning(self, "Carpeta de modelos",
                                    f"No caben: hacen falta {human(used)} y en {dest.drive} hay "
                                    f"{human(comps.free_disk_bytes(dest))} libres.")
                return
        elif QMessageBox.question(self, "Carpeta de modelos",
                                  f"Los modelos se descargarán en:\n{dest}\n\nLa app se reiniciará para aplicarlo.") \
                != QMessageBox.Yes:
            return
        self.relocate_models.emit(str(dest), move)

    def _render_status(self):
        p = palette(self.theme())
        done = 0
        for i, c in enumerate(self.cat):
            t = self.mgr.tasks.get(c.id)
            finished = c.installed() and (not t or t.status == "completado")
            done += finished
            self.table.setRowHidden(i, finished and not self.show_done)
            if finished:
                text, col = "✔ Instalado", p["ok"]
            elif t and t.active:
                text, col = f"{t.status.capitalize()} {t.progress * 100:.0f}%", p["accent"]
            elif t and t.status == "error":
                text, col = "✖ Error", p["err"]
            elif t and t.status == "pausado":
                text, col = f"⏸ Pausado {t.progress * 100:.0f}%", p["warn"]
            else:
                text, col = "Pendiente", p["muted"]
            self._set_location(i, c)
            item = self.table.item(i, 4)
            if item.text() != text:
                item.setText(text)
                item.setForeground(QColor(col))
                item.setToolTip(t.message if t else "")
        self._fit_table(done)

    def _fit_table(self, done: int) -> None:
        """Alto de la tabla según las filas visibles y texto del botón de los ya descargados."""
        visible = sum(not self.table.isRowHidden(i) for i in range(self.table.rowCount()))
        if visible != self._visible_rows:
            self._visible_rows = visible
            self.table.setFixedHeight(ROW_H * visible + self.table.horizontalHeader().height() + 6)
        self.done_toggle.setVisible(done > 0)
        self.done_toggle.setText(("▾  Ocultar" if self.show_done else "▸  Mostrar")
                                 + f" ya descargados ({done})")

    def _toggle_done(self) -> None:
        self.show_done = not self.show_done
        self._render_status()

    def show_cuda_check(self):
        from .cuda_check import CudaCheckDialog

        if self.cuda_dialog is None:
            self.cuda_dialog = CudaCheckDialog(self.mgr, self.theme, self.window(),
                                               open_downloads=self.open_downloads.emit)
        else:
            self.cuda_dialog.check()
        self.cuda_dialog.show()
        self.cuda_dialog.raise_()
        self.cuda_dialog.activateWindow()
        self.run_checks()

    def _update_totals(self):
        sel = [c for c in comps.CATALOG if self.boxes[c.id].isChecked() and not c.installed()]
        need = sum(c.size for c in sel)
        free = comps.free_disk_bytes(paths.MODELS_DIR)
        p = palette(self.theme())
        warn = f"  <span style='color:{p['err']}'>¡No alcanza el espacio!</span>" if need > free else ""
        self.totals.setText(f"Por descargar: <b>{human(need)}</b> ({len(sel)} componentes) · "
                            f"Libre en disco: <b>{human(free)}</b>{warn}")
        self.btn_dl.setEnabled(bool(sel))
        self.settings.setValue("selected_components",
                               ",".join(c.id for c in comps.CATALOG if self.boxes[c.id].isChecked()))

    def show_base_setup(self):
        from .base_setup import BaseSetupDialog

        if self.base_dialog is None:
            self.base_dialog = BaseSetupDialog(self.mgr, self.window(), open_downloads=self.open_downloads.emit)
        else:
            self.base_dialog.check()
        self.base_dialog.show()
        self.base_dialog.raise_()
        self.base_dialog.activateWindow()

    def download_selected(self):
        self.settings.setValue("hf_token", self.token.text().strip())
        for c in comps.CATALOG:
            if self.boxes[c.id].isChecked() and not c.installed():
                self.mgr.enqueue(c)
        self.open_downloads.emit()

    def missing_essentials(self) -> bool:
        return not all(comps.by_id(i).installed() for i in ("env", "hy21", "rembg"))
