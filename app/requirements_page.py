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

        # ---- Paquete sin internet
        sec4 = QLabel("Llevar a una PC sin internet (USB)")
        sec4.setObjectName("section")
        lay.addWidget(sec4)
        pk = QFrame()
        pk.setObjectName("card")
        pl = QVBoxLayout(pk)
        pl.setContentsMargins(16, 12, 16, 12)
        info = QLabel("Arma aquí (con internet, no hace falta NVIDIA) una carpeta con la app y <b>lo que marques "
                      "abajo en «Componentes para descargar»</b>: lo que falte se descarga primero y luego se "
                      "copia al paquete. «Motor de IA» y «UniRig» se guardan listos para instalar sin internet "
                      "(PyTorch CUDA, librerías y Python portátil). Copia la carpeta a la USB, pégala en la otra PC "
                      "y en Requisitos instala «Motor de IA».")
        info.setObjectName("muted")
        info.setWordWrap(True)
        pl.addWidget(info)
        opts = QHBoxLayout()
        self.pk_inst = QCheckBox("Incluir instaladores (CUDA 12.4, VS C++, Git · ~7 GB)")
        self.pk_inst.setChecked(True)
        self.pk_inst.stateChanged.connect(lambda _=0: self._update_pack_summary())
        self.pk_summary = QLabel()
        self.pk_summary.setObjectName("muted")
        for w in (self.pk_inst, self.pk_summary):
            opts.addWidget(w)
        opts.addStretch(1)
        b_all = QPushButton("Marcar todo")
        b_all.setToolTip("Marca todos los componentes de la tabla (menos el motor sin GPU)")
        b_all.clicked.connect(lambda: [cb.setChecked(cid != "cpu") for cid, cb in self.boxes.items()])
        opts.addWidget(b_all)
        self.btn_pack =QPushButton("💾  Crear paquete sin internet…")
        self.btn_pack.clicked.connect(self.make_offline_pack)
        opts.addWidget(self.btn_pack)
        pl.addLayout(opts)
        lay.addWidget(pk)

        # ---- Instalar en el disco de esta PC (sin la USB)
        sec5 = QLabel("Instalar en esta PC")
        sec5.setObjectName("section")
        lay.addWidget(sec5)
        lc = QFrame()
        lc.setObjectName("card")
        ll = QHBoxLayout(lc)
        ll.setContentsMargins(16, 12, 16, 12)
        linfo = QLabel("Copia la app al disco de esta PC para abrirla sin la USB: incluye Blender, el motor de IA "
                       "ya instalado y tu configuración, pero <b>no los modelos de IA</b> (ni el historial). La "
                       "copia los sigue buscando en la carpeta de modelos de arriba; puedes cambiarla después. "
                       "No usa internet y crea un acceso directo en el Escritorio.")
        linfo.setObjectName("muted")
        linfo.setWordWrap(True)
        ll.addWidget(linfo, 1)
        self.btn_local = QPushButton("🖥️  Instalar en esta PC (sin modelos)…")
        self.btn_local.clicked.connect(self.install_local)
        ll.addWidget(self.btn_local)
        lay.addWidget(lc)

        # ---- Componentes
        sec2 = QLabel("Componentes para descargar")
        sec2.setObjectName("section")
        lay.addWidget(sec2)
        self.table = QTableWidget(len(comps.CATALOG), 6)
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
        self.table.setMinimumHeight(ROW_H * len(comps.CATALOG) + 40)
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
        self._update_pack_summary()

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
        for i, c in enumerate(comps.CATALOG):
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
            self._set_location(i, c)
            item = self.table.item(i, 4)
            if item.text() != text:
                item.setText(text)
                item.setForeground(QColor(col))
                item.setToolTip(t.message if t else "")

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
        self._update_pack_summary()

    def _pack_selection(self) -> list[comps.Component]:
        # El motor sin GPU (CPU) no se empaqueta: la PC de destino usa el motor CUDA.
        return [c for c in comps.CATALOG if self.boxes[c.id].isChecked() and c.id != "cpu"]

    def _pack_bytes(self, sel: list[comps.Component], models_in_place: bool = False) -> int:
        need = 1024 ** 3  # app + Python portátil + código de los modelos
        for c in sel:
            if models_in_place and c.in_models_dir:
                continue
            if c.id == "env":
                need += 6 * 1024 ** 3  # librerías del motor (las de la tabla son lo instalado, no los .whl)
            elif c.id == "unirig":
                need += 4 * 1024 ** 3
            else:
                need += c.size
        if self.pk_inst.isChecked():
            need += 7 * 1024 ** 3
        return need

    def _update_pack_summary(self):
        sel = self._pack_selection()
        self.pk_summary.setText(f"{len(sel)} componentes marcados · paquete ~{human(self._pack_bytes(sel))}")

    def make_offline_pack(self):
        t = self.mgr.tasks.get("offline_pack")
        if t and t.active:
            self.open_downloads.emit()
            return
        dest = QFileDialog.getExistingDirectory(self, "Elige dónde crear el paquete (tu USB o un disco)",
                                                str(Path.home()))
        if not dest:
            return
        dest_p = Path(dest)
        sel = self._pack_selection()
        # Si los modelos ya están en la misma memoria (p. ej. E:\Models y el paquete en E:\), no se duplican:
        # el paquete apunta a esa carpeta con una ruta relativa.
        app_dir = (dest_p / "CRONO MODELADO 3D").resolve()
        mdir = paths.MODELS_DIR.resolve()
        in_place = (mdir.drive.lower() == app_dir.drive.lower() and mdir.drive != ""
                    and app_dir not in mdir.parents and mdir != app_dir / "models")
        need = self._pack_bytes(sel, in_place)
        free = comps.free_disk_bytes(dest_p)
        if free and free < need:
            if QMessageBox.question(
                    self, "Paquete sin internet",
                    f"El paquete ocupa ~{human(need)} y en {dest_p.anchor or dest} hay {human(free)} libres.\n"
                    "¿Crear igualmente?") != QMessageBox.Yes:
                return
        self.settings.setValue("hf_token", self.token.text().strip())
        ids = {c.id for c in sel}
        args = ["-Dest", str(dest_p)]
        if "env" not in ids:
            args.append("-NoGpu")
        if "unirig" in ids:
            args.append("-UniRig")
        if "blender" not in ids:
            args.append("-NoBlender")
        if self.pk_inst.isChecked():
            args.append("-Installers")
        # Modelos marcados: los que falten se descargan antes; el paquete espera a que terminen.
        models = [c for c in sel if c.in_models_dir]
        wait = []
        for c in models:
            if not c.installed():
                self.mgr.enqueue(c)
                wait.append(c.id)
        if models:
            lst = paths.DATA_DIR / "paquete_modelos.txt"
            lst.parent.mkdir(parents=True, exist_ok=True)
            rels = sorted({str(c.location().relative_to(paths.MODELS_DIR)) for c in models})
            lst.write_text("\n".join(rels) + "\n", encoding="utf-8")
            args += ["-ModelList", str(lst), "-ModelsDir", str(paths.MODELS_DIR)]
            if in_place:
                args.append("-ModelsInPlace")
        comp = comps.Component(
            id="offline_pack", name="Paquete sin internet (USB)",
            description=f"Se crea en {dest_p / 'CRONO MODELADO 3D'}", kind="env", estimate_bytes=need,
            needed_for="Instalar en otra PC", recommended=False, script="make_offline_pack.ps1",
            script_args=args, wait_for=wait)
        self.mgr.enqueue(comp)
        self.open_downloads.emit()
        QMessageBox.information(
            self, "Paquete sin internet",
            f"Creando el paquete en:\n{dest_p / 'CRONO MODELADO 3D'}\n\n"
            + (f"Los modelos ya están en esta memoria ({paths.MODELS_DIR}): no se copian, el paquete los usa "
               "desde ahí. Lleva las dos carpetas juntas, una al lado de la otra.\n\n" if in_place and models else "")
            + "Sigue el avance en ⬇︎ Descargas. "
            "Si se corta, vuelve a pulsar el botón con la misma carpeta: retoma lo que falta.")

    def show_base_setup(self):
        from .base_setup import BaseSetupDialog

        if self.base_dialog is None:
            self.base_dialog = BaseSetupDialog(self.mgr, self.window(), open_downloads=self.open_downloads.emit)
        else:
            self.base_dialog.check()
        self.base_dialog.show()
        self.base_dialog.raise_()
        self.base_dialog.activateWindow()

    def install_local(self):
        t = self.mgr.tasks.get("install_local")
        if t and t.active:
            self.open_downloads.emit()
            return
        start = Path("C:/") if Path("C:/").exists() else Path.home()
        dest = QFileDialog.getExistingDirectory(self, "Elige en qué disco o carpeta de esta PC instalar", str(start))
        if not dest:
            return
        app_dir = (Path(dest) / "CRONO MODELADO 3D").resolve()
        root = paths.ROOT.resolve()
        if app_dir == root or root in app_dir.parents:
            QMessageBox.warning(self, "Instalar en esta PC", f"La app ya está en:\n{root}\n\nElige otra carpeta.")
            return
        if app_dir.drive.lower() == root.drive.lower():
            if QMessageBox.question(
                    self, "Instalar en esta PC",
                    f"La app ya corre desde el disco {root.drive}. ¿Copiarla igualmente a\n{app_dir}?") != QMessageBox.Yes:
                return
        comp = comps.Component(
            id="install_local", name="Instalar en esta PC (sin modelos)",
            description=f"Se copia a {app_dir}", kind="env", estimate_bytes=0,
            needed_for="Usar la app sin la USB", recommended=False, script="install_local.ps1",
            script_args=["-Dest", str(app_dir), "-ModelsDir", str(paths.MODELS_DIR)])
        self.mgr.enqueue(comp)
        self.open_downloads.emit()
        QMessageBox.information(
            self, "Instalar en esta PC",
            f"Copiando la app a:\n{app_dir}\n\nSigue el avance en ⬇︎ Descargas. Al terminar ábrela con el acceso "
            "directo «CRONO MODELADO 3D» del Escritorio.\n\nLos modelos de IA se siguen leyendo de:\n"
            f"{paths.MODELS_DIR}\nSi están en la USB, conéctala para generar con IA, o cópialos al disco y "
            "cambia la carpeta de modelos en Requisitos.")

    def download_selected(self):
        self.settings.setValue("hf_token", self.token.text().strip())
        for c in comps.CATALOG:
            if self.boxes[c.id].isChecked() and not c.installed():
                self.mgr.enqueue(c)
        self.open_downloads.emit()

    def missing_essentials(self) -> bool:
        return not all(comps.by_id(i).installed() for i in ("env", "hy21", "rembg"))
