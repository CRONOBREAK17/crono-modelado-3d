"""Estudio VTuber: apartado propio para crear y usar avatares VTuber.

  · Crear 2D: describe tu personaje (la IA lo dibuja) o sube una imagen de frente, y se convierte en un
    modelo por capas que parpadea, respira, mueve el pelo, gira la cabeza y habla (vtuber2d.html).
  · Avatar 3D: convierte el modelo 3D actual en un .vrm (esqueleto, física del pelo y expresiones) y
    pruébalo aquí mismo en vivo.
  · En vivo: cámara (cara) y micrófono (boca) con MediaPipe en tu PC, expresiones con teclas 1-7, fondo
    transparente o verde y un enlace para usarlo en OBS como «Fuente de navegador».
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QSpinBox, QSplitter, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

EXPRESSIONS = [("neutral", "Normal", "1"), ("alegre", "Alegre", "2"), ("enojado", "Enojado", "3"),
               ("triste", "Triste", "4"), ("sorpresa", "Sorpresa", "5"), ("guino", "Guiño", "6"),
               ("dormido", "Dormido", "7")]
BACKGROUNDS = [("Degradado", "grid"), ("Transparente (OBS)", "transparent"), ("Verde (chroma)", "green"),
               ("Azul (chroma)", "blue"), ("Color…", "color")]


class ImageChoice(QToolButton):
    """Miniatura que se puede elegir (opciones que dibujó la IA)."""

    def __init__(self, pixmap: QPixmap, source: str):
        super().__init__()
        self.source = source
        self.setCheckable(True)
        self.setAutoExclusive(True)
        self.setIcon(pixmap)
        self.setIconSize(pixmap.size().scaled(118, 150, Qt.KeepAspectRatio))
        self.setFixedSize(126, 158)
        self.setStyleSheet("QToolButton{border:2px solid transparent;border-radius:10px;}"
                           "QToolButton:checked{border:2px solid #a78bfa;}")


class VtuberPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.settings = win.settings
        self.pending_chars: set[str] = set()
        self.pending_rigs: set[str] = set()
        self.current_rig: str | None = None      # ruta relativa de rig.json en el servidor
        self.current_vrm: str | None = None      # URL del .vrm en vivo (3D)
        self.mode = "2d"
        self.chosen_source: str | None = None    # "<trabajo>/<salida>" de la imagen elegida
        self.tracking = False
        self._build()
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._poll_status)

    # ------------------------------------------------------------------ interfaz
    def _build(self):
        split = QSplitter(Qt.Horizontal)
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 6)
        root.addWidget(split)

        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(420)
        self.tabs.addTab(self.win._page(self._tab_2d(), "VTUBER 2D", "Tu personaje, vivo",
                                        "De una imagen de frente a un modelo por capas que parpadea, respira, "
                                        "mueve el pelo, gira la cabeza y habla. Todo en tu PC."), "Crear 2D")
        self.tabs.addTab(self.win._page(self._tab_3d(), "VTUBER 3D", "Avatar VRM",
                                        "Convierte el modelo 3D actual en un avatar .vrm y pruébalo en vivo."),
                         "Avatar 3D")
        self.tabs.addTab(self.win._page(self._tab_live(), "EN VIVO", "Cámara, micrófono y OBS",
                                        "Tu cara mueve al avatar y tu voz su boca. Expresiones con teclas 1-7."),
                         "En vivo")
        left = QWidget()
        left.setObjectName("pane")
        left.setAttribute(Qt.WA_StyledBackground, True)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(10, 12, 10, 10)
        ll.addWidget(self.tabs)

        from app.viewer_host import RemoteViewer

        self.view = RemoteViewer()
        self.view.set_background(QColor("#0d0b16"))
        self.view.pageEvent.connect(self._on_page_event)
        self.view.loadFinished.connect(lambda ok: ok and self._push_settings())
        self.view.setHtml("<body style='background:#0d0b16;color:#8f88c2;font:14px Segoe UI;display:flex;"
                          "align-items:center;justify-content:center;height:95vh;text-align:center'>"
                          "Crea un personaje o elige uno de «Mis VTubers»</body>")
        center = QWidget()
        cl = QVBoxLayout(center)
        cl.setContentsMargins(4, 10, 4, 4)
        self.view_label = QLabel("Modelo: ninguno")
        self.view_label.setObjectName("muted")
        cl.addWidget(self.view_label)
        cl.addWidget(self.view, 1)
        ex = QHBoxLayout()
        self.expr_btns = {}
        for key, label, k in EXPRESSIONS:
            b = QPushButton(f"{label} ({k})")
            b.setObjectName("chip")
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.clicked.connect(lambda _=False, key=key: self.set_expression(key))
            self.expr_btns[key] = b
            ex.addWidget(b)
        self.expr_btns["neutral"].setChecked(True)
        cl.addLayout(ex)

        right = QWidget()
        right.setObjectName("pane")
        right.setAttribute(Qt.WA_StyledBackground, True)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(14, 14, 14, 14)
        k = QLabel("TUS MODELOS")
        k.setObjectName("kicker")
        rl.addWidget(k)
        t = QLabel("Mis VTubers")
        t.setObjectName("paneTitle")
        rl.addWidget(t)
        self.models = QListWidget()
        self.models.currentItemChanged.connect(self._on_model_selected)
        rl.addWidget(self.models, 1)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setFixedHeight(180)
        self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        rl.addWidget(self.preview)
        row = QHBoxLayout()
        self.btn_folder = QPushButton("Abrir carpeta")
        self.btn_folder.clicked.connect(self._open_folder)
        self.btn_snapshot = QPushButton("Captura PNG")
        self.btn_snapshot.clicked.connect(self._snapshot)
        row.addWidget(self.btn_folder)
        row.addWidget(self.btn_snapshot)
        rl.addLayout(row)
        right.setMinimumWidth(260)

        split.addWidget(left)
        split.addWidget(center)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([440, 760, 290])

    def _tab_2d(self) -> QWidget:
        from app.main import IMAGE_FILTER, FilePicker

        w = QWidget()
        f = QFormLayout(w)
        box = QGroupBox("1 · Crea tu personaje con IA")
        bf = QFormLayout(box)
        self.vt_prompt = QPlainTextEdit(str(self.settings.value("vt_prompt", "")))
        self.vt_prompt.setPlaceholderText("Ej.: chica de pelo plateado largo con flequillo, ojos violeta, "
                                          "orejas de gato, sudadera negra con capucha")
        self.vt_prompt.setFixedHeight(84)
        bf.addRow(self.vt_prompt)
        self.vt_count = QSpinBox()
        self.vt_count.setRange(1, 4)
        self.vt_count.setValue(int(self.settings.value("vt_count", 2)))
        self.vt_count.setSuffix(" opciones")
        bf.addRow("Cuántas", self.vt_count)
        self.vt_seed = QSpinBox()
        self.vt_seed.setRange(0, 2_000_000_000)
        self.vt_seed.setValue(int(self.settings.value("vt_seed", 1234)))
        bf.addRow("Semilla", self.vt_seed)
        gen = QPushButton("Dibujar personaje")
        gen.setMinimumHeight(36)
        gen.clicked.connect(self.run_character)
        self.btn_vt_draw = gen
        bf.addRow(gen)
        self.choices_box = QWidget()
        self.choices = QGridLayout(self.choices_box)
        self.choices.setContentsMargins(0, 0, 0, 0)
        bf.addRow(self.choices_box)
        f.addRow(box)

        box2 = QGroupBox("…o sube tu propia imagen")
        b2 = QVBoxLayout(box2)
        note = QLabel("De frente, de pecho para arriba, con los dos ojos y la boca a la vista y sin manos delante de "
                      "la cara. Anime, ilustración o chibi. El fondo se quita solo.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        b2.addWidget(note)
        self.vt_image = FilePicker("Imagen del personaje", IMAGE_FILTER, preview=True, preview_h=170)
        self.vt_image.edit.textChanged.connect(lambda t: t and self._uncheck_choices())
        b2.addWidget(self.vt_image)
        f.addRow(box2)

        go = QPushButton("2 · Convertir en VTuber 2D")
        go.setObjectName("primary")
        go.setMinimumHeight(42)
        go.clicked.connect(self.run_rig2d)
        self.btn_vt_rig = go
        f.addRow(go)
        how = QLabel("Separa cara, ojos (blanco, iris y pestañas), cejas, boca y pelo de delante; la IA de "
                     "relleno (LaMa) dibuja lo que quedaba tapado. Tarda 10-40 s en CPU.")
        how.setWordWrap(True)
        how.setObjectName("muted")
        f.addRow(how)
        return w

    def _tab_3d(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        vbox = QGroupBox("Avatar VTuber (.vrm) desde el modelo actual")
        vf = QFormLayout(vbox)
        vnote = QLabel("Para un personaje de cuerpo entero, de frente y con los brazos un poco separados (créalo en "
                       "Estudio → Imagen o Texto). Crea el esqueleto humanoide en pose T, la física del pelo, la boca "
                       "que se abre y expresiones (A I U E O, parpadeo, mirar, alegre, enojado, triste, divertido y "
                       "sorpresa). Se abre en VSeeFace, Warudo, VMagicMirror o VNyan.")
        vnote.setWordWrap(True)
        vnote.setObjectName("muted")
        vf.addRow(vnote)
        self.vt_model = QLabel("Modelo actual: ninguno")
        self.vt_model.setObjectName("muted")
        vf.addRow(self.vt_model)
        win = self.win
        win.vt_title = QLineEdit(str(self.settings.value("vt_title", "Mi avatar")))
        vf.addRow("Nombre", win.vt_title)
        win.vt_author = QLineEdit(str(self.settings.value("vt_author", "")))
        win.vt_author.setPlaceholderText("Tu nombre o el de tu estudio")
        vf.addRow("Autor", win.vt_author)
        win.vt_height = QDoubleSpinBox()
        win.vt_height.setRange(0.5, 3.0)
        win.vt_height.setSingleStep(0.05)
        win.vt_height.setDecimals(2)
        win.vt_height.setSuffix(" m")
        win.vt_height.setValue(float(self.settings.value("vt_height", 1.6)))
        vf.addRow("Altura", win.vt_height)
        win.vt_hair = QSpinBox()
        win.vt_hair.setRange(0, 16)
        win.vt_hair.setSpecialValueText("Automático")
        vf.addRow("Mechones con física", win.vt_hair)
        win.vt_commercial = QCheckBox("Permitir uso comercial (lo que marque la licencia del VRM)")
        win.vt_commercial.setChecked(str(self.settings.value("vt_commercial", "true")) == "true")
        vf.addRow(win.vt_commercial)
        vb = QPushButton("Crear avatar VTuber (.vrm)")
        vb.setObjectName("primary")
        vb.setMinimumHeight(40)
        vb.clicked.connect(win.run_vtuber)
        vf.addRow(vb)
        f.addRow(vbox)
        tbox = QGroupBox("Probar un .vrm en vivo")
        tl = QVBoxLayout(tbox)
        tn = QLabel("Abre un avatar .vrm (de aquí o de otro programa) para moverlo con tu cámara y micrófono.")
        tn.setWordWrap(True)
        tn.setObjectName("muted")
        tl.addWidget(tn)
        ob = QPushButton("Abrir .vrm…")
        ob.clicked.connect(self.open_vrm)
        tl.addWidget(ob)
        self.btn_vrm_last = QPushButton("Probar el último avatar creado")
        self.btn_vrm_last.clicked.connect(self.try_last_vrm)
        tl.addWidget(self.btn_vrm_last)
        f.addRow(tbox)
        return w

    def _tab_live(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        box = QGroupBox("Seguimiento")
        bf = QFormLayout(box)
        crow = QHBoxLayout()
        self.vt_camera = QComboBox()
        self.vt_camera.addItem("Cámara 1", 0)
        crow.addWidget(self.vt_camera, 1)
        rb = QPushButton("↻")
        rb.setFixedWidth(36)
        rb.setToolTip("Buscar cámaras y micrófonos")
        rb.clicked.connect(self.refresh_devices)
        crow.addWidget(rb)
        bf.addRow("Cámara", crow)
        self.vt_use_cam = QCheckBox("Usar la cámara (tu cara mueve al avatar)")
        self.vt_use_cam.setChecked(str(self.settings.value("vt_use_cam", "true")) == "true")
        bf.addRow(self.vt_use_cam)
        self.vt_mic = QComboBox()
        self.vt_mic.addItem("Micrófono predeterminado", None)
        bf.addRow("Micrófono", self.vt_mic)
        self.vt_use_mic = QCheckBox("Usar el micrófono (la boca se mueve al hablar)")
        self.vt_use_mic.setChecked(str(self.settings.value("vt_use_mic", "true")) == "true")
        bf.addRow(self.vt_use_mic)
        row = QHBoxLayout()
        self.btn_live = QPushButton("▶ Empezar en vivo")
        self.btn_live.setObjectName("primary")
        self.btn_live.setMinimumHeight(40)
        self.btn_live.clicked.connect(self.toggle_live)
        self.btn_center = QPushButton("Centrar")
        self.btn_center.setMinimumHeight(40)
        self.btn_center.clicked.connect(self.calibrate)
        row.addWidget(self.btn_live, 1)
        row.addWidget(self.btn_center)
        bf.addRow(row)
        self.live_status = QLabel("Apagado. Sin cámara, el avatar se mueve solo (respira, mira y parpadea).")
        self.live_status.setWordWrap(True)
        self.live_status.setObjectName("muted")
        bf.addRow(self.live_status)
        f.addRow(box)

        box2 = QGroupBox("Movimiento")
        mf = QFormLayout(box2)
        self.vt_mirror = QCheckBox("Espejo (como verte en un espejo)")
        self.vt_mirror.setChecked(str(self.settings.value("vt_mirror", "true")) == "true")
        mf.addRow(self.vt_mirror)
        self.vt_auto = QCheckBox("Moverse solo cuando no hay cámara")
        self.vt_auto.setChecked(str(self.settings.value("vt_auto", "true")) == "true")
        mf.addRow(self.vt_auto)
        self.vt_blink = QCheckBox("Parpadeo automático")
        self.vt_blink.setChecked(str(self.settings.value("vt_blink", "true")) == "true")
        mf.addRow(self.vt_blink)
        self.vt_physics = self._slider(int(self.settings.value("vt_physics", 100)), 0, 200)
        mf.addRow("Física del pelo", self.vt_physics)
        self.vt_head = self._slider(int(self.settings.value("vt_head", 100)), 30, 200)
        mf.addRow("Giro de cabeza", self.vt_head)
        self.vt_smooth = self._slider(int(self.settings.value("vt_smooth", 35)), 5, 90)
        mf.addRow("Suavizado", self.vt_smooth)
        for wdg in (self.vt_mirror, self.vt_auto, self.vt_blink):
            wdg.toggled.connect(self._push_settings)
        for wdg in (self.vt_physics, self.vt_head, self.vt_smooth):
            wdg.valueChanged.connect(self._push_settings)
        f.addRow(box2)

        box3 = QGroupBox("Fondo y OBS")
        of = QFormLayout(box3)
        self.vt_bg = QComboBox()
        for label, key in BACKGROUNDS:
            self.vt_bg.addItem(label, key)
        self.vt_bg.setCurrentIndex(max(0, self.vt_bg.findData(self.settings.value("vt_bg", "grid"))))
        self.vt_bg.currentIndexChanged.connect(self._on_bg)
        self._bg_color = str(self.settings.value("vt_bg_color", "#ff00ff"))
        of.addRow("Fondo", self.vt_bg)
        obs = QPushButton("Copiar enlace para OBS")
        obs.setMinimumHeight(36)
        obs.clicked.connect(self.copy_obs_link)
        self.btn_obs = obs
        of.addRow(obs)
        ow = QPushButton("Abrir en una ventana aparte")
        ow.clicked.connect(self.open_external)
        of.addRow(ow)
        on = QLabel("En OBS: Fuentes → + → Navegador → pega el enlace, ancho 1080 y alto 1920 (o 1920×1080). "
                    "El fondo ya sale transparente. La cámara la sigue leyendo esta app: déjala abierta.")
        on.setWordWrap(True)
        on.setObjectName("muted")
        of.addRow(on)
        f.addRow(box3)
        return w

    @staticmethod
    def _slider(value: int, lo: int, hi: int) -> QSlider:
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(value)
        return s

    # ------------------------------------------------------------------ crear 2D
    def run_character(self):
        prompt = self.vt_prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.information(self, "VTuber", "Describe a tu personaje: pelo, ojos, ropa, accesorios…")
            return
        s = self.settings
        s.setValue("vt_prompt", prompt)
        s.setValue("vt_count", self.vt_count.value())
        s.setValue("vt_seed", self.vt_seed.value())
        job = self.win._submit("vtuber_character", {"prompt": prompt, "count": self.vt_count.value(),
                                                    "seed": self.vt_seed.value()})
        if job:
            self.pending_chars.add(job["id"])
            self.vt_seed.setValue(self.vt_seed.value() + self.vt_count.value())  # la próxima vez, otras caras
            self.btn_vt_draw.setText("Dibujando… (puedes pedir más)")

    def _uncheck_choices(self):
        self.chosen_source = None
        for i in range(self.choices.count()):
            b = self.choices.itemAt(i).widget()
            if isinstance(b, ImageChoice):
                b.setAutoExclusive(False)
                b.setChecked(False)
                b.setAutoExclusive(True)

    def _show_choices(self, job: dict):
        while self.choices.count():
            it = self.choices.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        keys = sorted(k for k in job.get("outputs", {}) if k.startswith("image"))
        for i, key in enumerate(keys):
            try:
                data = self.win.api.client.get(self.win.api.file_url(job["outputs"][key]), timeout=20).content
            except Exception:  # noqa: BLE001
                continue
            pm = QPixmap()
            pm.loadFromData(data)
            b = ImageChoice(pm.scaled(118, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation), f"{job['id']}/{key}")
            b.clicked.connect(lambda _=False, b=b: self._choose(b))
            self.choices.addWidget(b, i // 3, i % 3)
            if i == 0:
                b.setChecked(True)
                self._choose(b)

    def _choose(self, b: ImageChoice):
        self.chosen_source = b.source
        self.vt_image.edit.blockSignals(True)
        self.vt_image.edit.clear()
        self.vt_image.edit.blockSignals(False)
        self.vt_image._update_preview("")

    def run_rig2d(self):
        img = self.vt_image.path()
        if img:
            job = self.win._submit("vtuber2d", {}, [img])
        elif self.chosen_source:
            job = self.win._submit("vtuber2d", {"source": self.chosen_source})
        else:
            QMessageBox.information(self, "VTuber", "Primero dibuja un personaje con IA y elige una opción, o sube "
                                                    "una imagen tuya.")
            return
        if job:
            self.pending_rigs.add(job["id"])
            self.btn_vt_rig.setText("Convirtiendo… 0%")

    # ------------------------------------------------------------------ trabajos
    def on_jobs(self, jobs: dict, prev: dict):
        """Lo llama la ventana principal cada vez que llega la lista de trabajos."""
        for jid in list(self.pending_rigs):
            j = jobs.get(jid)
            if j and j["status"] == "running":
                self.btn_vt_rig.setText(f"Convirtiendo… {int(j['progress'] * 100)}% · {j.get('message') or ''}"[:60])
        for jid, j in jobs.items():
            old = prev.get(jid, {})
            if j["status"] in ("done", "error") and old.get("status") != j["status"]:
                if jid in self.pending_chars:
                    self.pending_chars.discard(jid)
                    self.btn_vt_draw.setText("Dibujar personaje")
                    if j["status"] == "done":
                        self._show_choices(j)
                if jid in self.pending_rigs:
                    self.pending_rigs.discard(jid)
                    self.btn_vt_rig.setText("2 · Convertir en VTuber 2D")
                    if j["status"] == "done":
                        self._refresh_models(jobs, select=jid)
                        continue
            if j.get("kind") == "vtuber" and j["status"] == "done" and old.get("status") != "done":
                self.btn_vrm_last.setEnabled(True)
        if {j for j in jobs if jobs[j].get("kind") == "vtuber2d"} != {j for j in prev if prev[j].get("kind") == "vtuber2d"} \
                or not self.models.count():
            self._refresh_models(jobs)

    def _refresh_models(self, jobs: dict, select: str | None = None):
        cur = select or (self.models.currentItem().data(Qt.UserRole) if self.models.currentItem() else None)
        self.models.blockSignals(True)
        self.models.clear()
        import time

        for j in sorted(jobs.values(), key=lambda j: -j["created"]):
            if j.get("kind") != "vtuber2d" or j["status"] != "done" or "rig" not in j.get("outputs", {}):
                continue
            it = QListWidgetItem(f"VTuber 2D · {time.strftime('%d/%m %H:%M', time.localtime(j['created']))}")
            it.setData(Qt.UserRole, j["id"])
            self.models.addItem(it)
            if j["id"] == cur:
                self.models.setCurrentItem(it)
        self.models.blockSignals(False)
        if not select and not self.current_rig and self.mode == "2d" and self.models.count():
            self.models.setCurrentRow(0)  # al entrar, se abre el último VTuber creado
            return
        if select and self.models.currentItem():
            self._on_model_selected(self.models.currentItem())

    def _on_model_selected(self, cur, _prev=None):
        if not cur:
            return
        job = self.win.jobs.get(cur.data(Qt.UserRole))
        if not job:
            return
        self.load_rig(job["outputs"]["rig"])
        prev = job["outputs"].get("preview")
        if prev:
            try:
                pm = QPixmap()
                pm.loadFromData(self.win.api.client.get(self.win.api.file_url(prev), timeout=10).content)
                self.preview.setPixmap(pm.scaled(self.preview.width() - 4, 176, Qt.KeepAspectRatio,
                                                 Qt.SmoothTransformation))
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ visor
    def rig_url(self, bg: str | None = None) -> str:
        base = self.win.server_url.rstrip("/")
        rig = quote(f"{base}/files/{self.current_rig}", safe=":/")
        return f"{base}/viewer/vtuber2d.html?rig={rig}&bg={quote(bg or self._bg_param())}"

    def load_rig(self, rel: str):
        self.mode, self.current_rig = "2d", rel
        self.view_label.setText(f"Modelo: VTuber 2D ({rel.split('/')[0]})")
        self.view.setUrl(QUrl(self.rig_url(self._bg_param(app=True)) + "&ui=1"))

    def open_vrm(self):
        path, _ = QFileDialog.getOpenFileName(self, "Abrir avatar VRM", str(self.settings.value("vt_dir", "")),
                                              "Avatar VRM (*.vrm)")
        if not path:
            return
        job = self.win._submit("import", {}, [Path(path)])
        if job:
            self._vrm_import = job["id"]
            self.view_label.setText("Cargando el avatar…")

    def try_last_vrm(self):
        jobs = sorted((j for j in self.win.jobs.values() if j.get("kind") == "vtuber" and j["status"] == "done"
                       and "vrm" in j.get("outputs", {})), key=lambda j: -j["created"])
        if not jobs:
            QMessageBox.information(self, "VTuber", "Aún no has creado un avatar .vrm. Usa el botón de arriba "
                                                    "o abre uno con «Abrir .vrm…».")
            return
        self.load_vrm(self.win.api.file_url(jobs[0]["outputs"]["vrm"]))

    def load_vrm(self, url: str):
        self.mode, self.current_vrm = "3d", url
        self.view_label.setText("Modelo: avatar 3D (.vrm)")
        self.view.setUrl(QUrl(f"{self.win.server_url.rstrip('/')}/viewer/"))
        QTimer.singleShot(2500, lambda: self.view.run_js(
            f"window.loadModel && window.loadModel({json.dumps(url)}); setTimeout(()=>window.setLive && "
            f"window.setLive({'true' if self.tracking else 'false'}), 1500)"))

    def check_vrm_import(self, job: dict):
        if job["id"] == getattr(self, "_vrm_import", None):
            self._vrm_import = None
            mesh = job.get("outputs", {}).get("mesh")
            if mesh:
                self.load_vrm(self.win.api.file_url(mesh))

    def _bg_param(self, app: bool = False) -> str:
        key = self.vt_bg.currentData() if hasattr(self, "vt_bg") else "grid"
        if key == "color":
            return self._bg_color
        if app and key == "transparent":
            return "grid"  # dentro de la app se ve el degradado; OBS recibe el fondo transparente
        return key

    def _on_bg(self):
        key = self.vt_bg.currentData()
        if key == "color":
            from PySide6.QtWidgets import QColorDialog

            c = QColorDialog.getColor(QColor(self._bg_color), self, "Color de fondo")
            if c.isValid():
                self._bg_color = c.name()
                self.settings.setValue("vt_bg_color", self._bg_color)
        self.settings.setValue("vt_bg", key)
        if self.mode == "2d":
            self.view.run_js(f"window.vt && vt.setBackground({json.dumps(self._bg_param(app=True))})")

    def _push_settings(self, *_):
        s = self.settings
        s.setValue("vt_mirror", "true" if self.vt_mirror.isChecked() else "false")
        s.setValue("vt_auto", "true" if self.vt_auto.isChecked() else "false")
        s.setValue("vt_blink", "true" if self.vt_blink.isChecked() else "false")
        s.setValue("vt_physics", self.vt_physics.value())
        s.setValue("vt_head", self.vt_head.value())
        s.setValue("vt_smooth", self.vt_smooth.value())
        if self.mode != "2d":
            return
        cfg = {"mirror": not self.vt_mirror.isChecked(), "auto": self.vt_auto.isChecked(),
               "blink": self.vt_blink.isChecked(), "physics": self.vt_physics.value() / 100,
               "headGain": self.vt_head.value() / 100, "smoothing": self.vt_smooth.value() / 100}
        self.view.run_js(f"window.vt && vt.setMany({json.dumps(cfg)})")

    def set_expression(self, key: str):
        if self.mode == "2d":
            self.view.run_js(f"window.vt && vt.setExpression({json.dumps(key)})")
        else:
            vrm = {"neutral": "", "alegre": "Joy", "enojado": "Angry", "triste": "Sorrow", "sorpresa": "Surprised",
                   "guino": "Blink_R", "dormido": "Blink"}[key]
            self.view.run_js(f"window.setExpression && window.setExpression({json.dumps(vrm)})")

    def _on_page_event(self, data: dict):
        if data.get("type") == "vtuber_ready":
            self._push_settings()
        elif data.get("type") == "vtuber_expression":
            b = self.expr_btns.get(data.get("name"))
            if b:
                b.setChecked(True)
        elif data.get("type") == "vtuber_error":
            self.view_label.setText(f"No se pudo abrir el modelo: {data.get('message')}")

    def _snapshot(self):
        if self.mode != "2d" or not self.current_rig:
            QMessageBox.information(self, "VTuber", "Abre primero un VTuber 2D.")
            return
        QDesktopServices.openUrl(QUrl(self.rig_url("transparent") + "&ui=1"))
        self.win.statusBar().showMessage("Se abrió en tu navegador: clic derecho → Guardar imagen como… "
                                         "(la imagen sale con fondo transparente).", 10000)

    def _open_folder(self):
        it = self.models.currentItem()
        if not it:
            return
        from app.paths import DATA_DIR

        folder = DATA_DIR / "jobs" / it.data(Qt.UserRole) / "vtuber2d"
        if folder.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        else:
            QMessageBox.information(self, "VTuber", "La carpeta está en la PC del servidor:\n" + str(folder))

    def copy_obs_link(self):
        if self.mode == "3d":
            QMessageBox.information(self, "VTuber", "Para OBS usa un VTuber 2D. Con un avatar 3D (.vrm) captura "
                                                    "esta ventana en OBS («Captura de ventana») o ábrelo en "
                                                    "VSeeFace o Warudo.")
            return
        if self.current_rig:
            url = self.rig_url("transparent" if self.vt_bg.currentData() in ("grid", "transparent") else None)
        else:
            QMessageBox.information(self, "VTuber", "Abre primero un VTuber de «Mis VTubers».")
            return
        QGuiApplication.clipboard().setText(url)
        self.win.statusBar().showMessage("Enlace copiado. En OBS: Fuente de navegador → pégalo en URL.", 10000)

    def open_external(self):
        if self.current_rig:
            QDesktopServices.openUrl(QUrl(self.rig_url() + "&ui=1"))

    # ------------------------------------------------------------------ en vivo
    def refresh_devices(self):
        try:
            d = self.win.api.client.get(f"{self.win.server_url.rstrip('/')}/vtuber/devices", timeout=15).json()
        except Exception as exc:  # noqa: BLE001
            self.live_status.setText(f"No pude preguntar al servidor: {exc}")
            return
        cur_cam = self.vt_camera.currentData()
        self.vt_camera.clear()
        for c in d.get("cameras") or [{"index": 0, "name": "Cámara 1"}]:
            self.vt_camera.addItem(c["name"], c["index"])
        self.vt_camera.setCurrentIndex(max(0, self.vt_camera.findData(cur_cam)))
        self.vt_mic.clear()
        self.vt_mic.addItem("Micrófono predeterminado", None)
        for m in d.get("mics") or []:
            self.vt_mic.addItem(m["name"], m["index"])
        self.live_status.setText(f"{self.vt_camera.count()} cámara(s) y {self.vt_mic.count() - 1} micrófono(s).")

    def toggle_live(self):
        base = self.win.server_url.rstrip("/")
        if self.tracking:
            try:
                self.win.api.client.post(f"{base}/vtuber/stop", timeout=10)
            except Exception:  # noqa: BLE001
                pass
            self._set_live(False)
            return
        s = self.settings
        s.setValue("vt_use_cam", "true" if self.vt_use_cam.isChecked() else "false")
        s.setValue("vt_use_mic", "true" if self.vt_use_mic.isChecked() else "false")
        cfg = {"camera": self.vt_camera.currentData() if self.vt_use_cam.isChecked() else -1,
               "mic": self.vt_use_mic.isChecked(), "mic_device": self.vt_mic.currentData()}
        try:
            r = self.win.api.client.post(f"{base}/vtuber/track", data={"config_json": json.dumps(cfg)}, timeout=20)
            r.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "VTuber", f"No se pudo empezar el seguimiento:\n{exc}")
            return
        self._set_live(True)

    def _set_live(self, on: bool):
        self.tracking = on
        self.btn_live.setText("■ Parar" if on else "▶ Empezar en vivo")
        if on:
            self.status_timer.start(1000)
        else:
            self.status_timer.stop()
            self.live_status.setText("Apagado.")
        if self.mode == "3d":
            self.view.run_js(f"window.setLive && window.setLive({'true' if on else 'false'})")

    def calibrate(self):
        try:
            self.win.api.client.post(f"{self.win.server_url.rstrip('/')}/vtuber/calibrate", timeout=5)
            self.win.statusBar().showMessage("Mira de frente a la cámara: esa será tu postura «recta».", 6000)
        except Exception:  # noqa: BLE001
            pass

    def _poll_status(self):
        try:
            st = self.win.api.client.get(f"{self.win.server_url.rstrip('/')}/vtuber/status", timeout=2).json()
        except Exception:  # noqa: BLE001
            return
        if st.get("error"):
            self.live_status.setText("⚠ " + st["error"])
            if not st.get("running"):
                self._set_live(False)
                self.live_status.setText("⚠ " + st["error"])
            return
        face = st.get("state", {}).get("face")
        voice = st.get("state", {}).get("voice", 0)
        parts = []
        if st.get("camera") is not None:
            parts.append(f"cámara {st['fps']:.0f} fps · " + ("cara ✓" if face else "no veo tu cara"))
        if st.get("mic"):
            parts.append("voz " + "▮" * int(voice * 8) + "▯" * (8 - int(voice * 8)))
        self.live_status.setText(" · ".join(parts) or "En vivo")

    def shutdown(self):
        if self.tracking:
            try:
                self.win.api.client.post(f"{self.win.server_url.rstrip('/')}/vtuber/stop", timeout=3)
            except Exception:  # noqa: BLE001
                pass
        self.view.shutdown()

    def showEvent(self, e):  # noqa: N802
        super().showEvent(e)
        cur = getattr(self.win, "current_label", None)
        if cur is not None:
            self.vt_model.setText(cur.text())
        if self.vt_mic.count() <= 1:
            QTimer.singleShot(300, self.refresh_devices)
