"""Estudio VTuber: apartado propio para crear y usar avatares VTuber, paso a paso.

  · VTuber 2D (cualquier PC): describes tu personaje y la IA lo dibuja, o subes una imagen de frente;
    se separa en capas y queda listo para moverse (parpadea, respira, mueve el pelo, gira y habla).
  · Avatar 3D (.vrm): necesita el CUERPO ENTERO en 3D. Se crea desde una descripción, una imagen de cuerpo
    entero o el modelo 3D actual, y se le pone esqueleto, física del pelo y expresiones.
  · En vivo: cámara (cara) y micrófono (boca) en tu PC, expresiones con teclas 1-8, fondo transparente o
    verde y un enlace para OBS.

Antes de cada paso la página pregunta al servidor qué tiene (/vtuber/check) y lo muestra: qué falta, para
qué sirve y un botón a Requisitos. Así ningún botón falla sin explicar por qué.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import quote

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QSizePolicy, QSlider, QSpinBox, QSplitter, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

EXPRESSIONS = [("neutral", "Normal", "1"), ("alegre", "Alegre", "2"), ("enojado", "Enojado", "3"),
               ("triste", "Triste", "4"), ("sorpresa", "Sorpresa", "5"), ("guino", "Guiño", "6"),
               ("dormido", "Dormido", "7"), ("sonrojado", "Sonrojado", "8")]
BACKGROUNDS = [("Degradado", "grid"), ("Transparente (OBS)", "transparent"), ("Verde (chroma)", "green"),
               ("Azul (chroma)", "blue"), ("Color…", "color")]
AVATAR_KINDS = ("vtuber", "vtuber3d")
# (texto, valor, ¿necesita GPU NVIDIA?)
DRAW_MODELS = [("Automático (la mejor que tengas)", "auto", False),
               ("Animagine XL 4.0 · anime de calidad", "animagine", True),
               ("SDXL-Turbo · rápido", "sdxl", True),
               ("SD-Turbo · sin GPU (más simple)", "cpu", False)]
SHAPE_MODELS = [("Automático (la mejor que tengas)", "auto", False),
                ("Hunyuan3D 2.1 · calidad", "hunyuan21", True),
                ("Hunyuan3D 2 mini · rápido", "hunyuan2mini", True),
                ("Stable Fast 3D · vista previa", "sf3d", True),
                ("TripoSR · sin GPU (simple, lento)", "triposr", False)]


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


class ReqCard(QFrame):
    """Lo que hace falta para un paso: ✓ lo que ya tienes, ✗ lo que falta y para qué sirve."""

    def __init__(self, page, groups: list[str]):
        super().__init__()
        self.page, self.groups = page, groups
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        self.head = QLabel()
        self.head.setWordWrap(True)
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.RichText)
        self.btn = QPushButton("Ir a Requisitos a descargarlo")
        self.btn.clicked.connect(lambda: page.win.show_page("req"))
        lay.addWidget(self.head)
        lay.addWidget(self.body)
        lay.addWidget(self.btn)
        self.refresh()

    def set_groups(self, groups: list[str]):
        self.groups = groups
        self.refresh()

    def missing(self) -> list[str]:
        return [i["name"] for i in self.items() if i["required"] and not i["ok"]]

    def items(self) -> list[dict]:
        req = self.page.req or {}
        seen, out = set(), []
        for g in self.groups:
            for it in req.get(g, []):
                if it["name"] not in seen:
                    seen.add(it["name"])
                    out.append(it)
        return out

    def refresh(self):
        items = self.items()
        if self.page.req is None:
            self.head.setText("Revisando lo que tienes instalado…")
            self.body.setText("")
            self.btn.hide()
            return
        miss = self.missing()
        if miss:
            self.head.setText(f"<b style='color:#ff7a90'>Falta descargar {len(miss)} cosa(s) para este paso</b>")
        else:
            self.head.setText("<b style='color:#5ee6a8'>Tienes todo lo necesario ✓</b>")
        rows = []
        for it in items:
            if it["ok"]:
                rows.append(f"<span style='color:#5ee6a8'>✓</span> {it['name']}")
            elif it["required"]:
                rows.append(f"<span style='color:#ff7a90'>✗ {it['name']}</span> — <i>para {it['why']}</i>")
            else:
                rows.append(f"<span style='color:#f5c86b'>○ {it['name']}</span> — <i>opcional: {it['why']}</i>")
        self.body.setText("<br>".join(rows))
        self.btn.setVisible(bool(miss) or any(not i["ok"] for i in items))


class VtuberPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.settings = win.settings
        self.req: dict | None = None
        self.cards: list[ReqCard] = []
        self.pending_chars: dict[str, bool] = {}   # trabajo de dibujo -> convertir solo al terminar
        self.pending_rigs: set[str] = set()
        self.pending_3d: set[str] = set()
        self.current_rig: str | None = None      # ruta relativa de rig.json en el servidor
        self.current_vrm: str | None = None      # URL del .vrm en el visor
        self.current_vrm_rel: str | None = None  # ruta relativa del .vrm en el servidor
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
        self.tabs.setMinimumWidth(290)
        self.tabs.addTab(self.win._page(self._tab_2d(), "VTUBER 2D · FUNCIONA SIN GPU", "Tu VTuber 2D en 2 pasos",
                                        "Un personaje dibujado que parpadea, respira, mueve el pelo, gira la cabeza "
                                        "y habla. Lo más rápido para empezar a hacer stream."), "1 · VTuber 2D")
        self.tabs.addTab(self.win._page(self._tab_3d(), "VTUBER 3D · MEJOR CON GPU", "Avatar 3D (.vrm)",
                                        "Un personaje 3D de cuerpo entero con esqueleto y expresiones, para "
                                        "VSeeFace, Warudo o VNyan."), "2 · Avatar 3D")
        self.tabs.addTab(self.win._page(self._tab_live(), "EN VIVO", "Cámara, micrófono y OBS",
                                        "Tu cara mueve al avatar y tu voz su boca. Expresiones con teclas 1-8."),
                         "3 · En vivo")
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
        self.view.setHtml("<body style='background:#0d0b16;color:#8f88c2;font:15px Segoe UI;display:flex;"
                          "align-items:center;justify-content:center;height:95vh;text-align:center;line-height:1.7'>"
                          "<div><b style='font-size:20px;color:#c9c2ff'>Crea tu VTuber</b><br>"
                          "1 · Describe tu personaje (o sube una imagen) a la izquierda<br>"
                          "2 · Pulsa «Crear mi VTuber 2D» y espera<br>"
                          "3 · Aquí aparece moviéndose. En «En vivo» lo mueves con tu cámara</div></body>")
        center = QWidget()
        cl = QVBoxLayout(center)
        cl.setContentsMargins(4, 10, 4, 4)
        self.view_label = QLabel("Modelo: ninguno")
        self.view_label.setObjectName("muted")
        self._center_bar = QHBoxLayout()
        self._center_bar.addWidget(self.view_label, 1)
        cl.addLayout(self._center_bar)
        cl.addWidget(self.view, 1)
        # Tarjeta de estado abajo al centro: qué se está creando, cuánto va y si salió bien o mal.
        self.job_card = QFrame()
        self.job_card.setObjectName("card")
        self.job_card.setMinimumWidth(300)
        self.job_card.setMaximumWidth(620)
        jl = QVBoxLayout(self.job_card)
        jl.setContentsMargins(16, 10, 16, 12)
        self.job_title = QLabel()
        self.job_title.setTextFormat(Qt.RichText)
        self.job_text = QLabel()
        self.job_text.setWordWrap(True)
        self.job_text.setObjectName("muted")
        self.job_bar = QProgressBar()
        self.job_bar.setTextVisible(False)
        self.job_bar.setFixedHeight(8)
        jl.addWidget(self.job_title)
        jl.addWidget(self.job_text)
        jl.addWidget(self.job_bar)
        self.job_card.hide()
        self._job_t0 = 0.0
        self.job_hide = QTimer(self)
        self.job_hide.setSingleShot(True)
        self.job_hide.timeout.connect(self.job_card.hide)
        jrow = QHBoxLayout()
        jrow.addStretch(1)
        jrow.addWidget(self.job_card)
        jrow.addStretch(1)
        cl.addLayout(jrow)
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
        self.models_empty = QLabel("Aún no tienes ninguno. Cuando crees uno aparece aquí; haz clic para verlo.")
        self.models_empty.setWordWrap(True)
        self.models_empty.setObjectName("muted")
        rl.addWidget(self.models_empty)
        self.models = QListWidget()
        self.models.currentItemChanged.connect(self._on_model_selected)
        self.models.setMaximumHeight(150)
        rl.addWidget(self.models)
        self.preview = QLabel()  # miniatura de los avatares 3D (los 2D ya se ven en el visor)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setFixedHeight(180)
        self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.preview.hide()
        rl.addWidget(self.preview)
        from PySide6.QtWidgets import QScrollArea

        from app.vtuber_look import LookPanel

        self.look_box = QGroupBox("Apariencia")
        lb = QVBoxLayout(self.look_box)
        self.look_panel = LookPanel()
        self.look_panel.changed.connect(self._on_look)
        lb.addWidget(self.look_panel)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(self.look_box)
        self.look_scroll = scroll
        scroll.hide()
        rl.addWidget(scroll, 1)
        self.look_hint = QLabel("Elige un VTuber 2D para cambiarle la piel, el pelo, los ojos o la ropa.")
        self.look_hint.setWordWrap(True)
        self.look_hint.setObjectName("muted")
        rl.addWidget(self.look_hint)
        rl.addStretch(0)
        row = QHBoxLayout()
        self.btn_folder = QPushButton("Abrir carpeta")
        self.btn_folder.clicked.connect(self._open_folder)
        self.btn_snapshot = QPushButton("Captura PNG")
        self.btn_snapshot.clicked.connect(self._snapshot)
        row.addWidget(self.btn_folder)
        row.addWidget(self.btn_snapshot)
        rl.addLayout(row)
        self.btn_save_vrm = QPushButton("Guardar .vrm…")
        self.btn_save_vrm.clicked.connect(self.save_vrm)
        self.btn_save_vrm.hide()
        rl.addWidget(self.btn_save_vrm)
        self.btn_psd = QPushButton("Exportar PSD por capas (Live2D)…")
        self.btn_psd.setToolTip("PSD con una capa por pieza y nombres estándar (face, eyewhite, irides, eyelash, "
                                "eyebrow, mouth, front hair). Ábrelo en Live2D Cubism Editor o en PSD2Live para "
                                "sacar el .moc3 para VTube Studio.")
        self.btn_psd.clicked.connect(self.export_psd)
        self.btn_psd.hide()
        rl.addWidget(self.btn_psd)
        self.pending_psd: str | None = None
        right.setMinimumWidth(240)

        split.addWidget(left)
        split.addWidget(center)
        split.addWidget(right)
        from app.layout import SplitFitter, pane_toggle

        self.split_fit = SplitFitter(split, left=(0.22, 320, 420), right=(0.17, 250, 320))
        self._center_bar.insertWidget(0, pane_toggle(self.split_fit, 0, "◀ Pasos", "▶ Pasos",
                                                     "Plegar o mostrar los pasos"))
        self._center_bar.addWidget(pane_toggle(self.split_fit, 2, "Mis VTubers ▶", "◀ Mis VTubers",
                                               "Plegar o mostrar tus VTubers y la paleta"))

    def _model_combo(self, models: list, key: str) -> QComboBox:
        cb = QComboBox()
        for text, value, gpu in models:
            cb.addItem(text + ("  — necesita GPU" if gpu else ""), value)
        i = cb.findData(str(self.settings.value(key, "auto")))
        cb.setCurrentIndex(max(0, i))
        cb.currentIndexChanged.connect(lambda _=0: self.settings.setValue(key, cb.currentData()))
        cb.setToolTip("Qué IA se usa. «Automático» elige la mejor que tengas descargada para tu PC.")
        return cb

    def _needs_gpu_blocked(self, cb: QComboBox, models: list, where: str) -> bool:
        """Si eligió una IA que necesita GPU y esta PC no tiene, lo dice claro y no envía nada."""
        value = cb.currentData()
        needs = next((g for _, v, g in models if v == value), False)
        if not needs or (self.req or {}).get("gpu"):
            return False
        name = cb.currentText().split("  —")[0]
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("VTuber")
        box.setText(f"«{name}» necesita una GPU NVIDIA y esta PC no tiene.")
        box.setInformativeText(f"Cambia «{where}» a «Automático» o a la opción sin GPU, o créalo en la PC con "
                               "la RTX.")
        auto = box.addButton("Usar Automático", QMessageBox.AcceptRole)
        box.addButton("Cerrar", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is auto:
            cb.setCurrentIndex(0)
            return False
        return True

    def _card(self, groups: list[str]) -> ReqCard:
        c = ReqCard(self, groups)
        self.cards.append(c)
        return c

    @staticmethod
    def _note(text: str) -> QLabel:
        lb = QLabel(text)
        lb.setWordWrap(True)
        lb.setObjectName("muted")
        return lb

    @staticmethod
    def _mode_buttons(labels: list[str], on_change, vertical: bool = False) -> tuple[QWidget, QButtonGroup]:
        w = QWidget()
        lay = QVBoxLayout(w) if vertical else QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        grp = QButtonGroup(w)
        for i, text in enumerate(labels):
            b = QPushButton(text)
            b.setObjectName("chip")
            b.setCheckable(True)
            b.setMinimumWidth(40)
            grp.addButton(b, i)
            lay.addWidget(b)
        grp.button(0).setChecked(True)
        grp.idClicked.connect(on_change)
        return w, grp

    def _tab_2d(self) -> QWidget:
        from app.main import IMAGE_FILTER, FilePicker

        w = QWidget()
        f = QVBoxLayout(w)
        f.setSpacing(10)
        step1 = QGroupBox("Paso 1 · ¿Cómo es tu personaje?")
        s1 = QVBoxLayout(step1)
        modes, self.mode2d = self._mode_buttons(["Lo describo", "Subo una imagen"],
                                                self._on_mode2d)
        s1.addWidget(modes)
        self.stack2d = QStackedWidget()
        desc = QWidget()
        dl = QFormLayout(desc)
        dl.setContentsMargins(0, 4, 0, 0)
        self.vt_prompt = QPlainTextEdit(str(self.settings.value("vt_prompt", "")))
        self.vt_prompt.setPlaceholderText("Ej.: chica de pelo negro largo con mechas azules, ojos café, sudadera "
                                          "negra, aretes, estilo emo")
        self.vt_prompt.setFixedHeight(80)
        dl.addRow(self.vt_prompt)
        self.vt_count = QSpinBox()
        self.vt_count.setRange(1, 4)
        self.vt_count.setValue(int(self.settings.value("vt_count", 1)))
        self.vt_count.setSuffix(" opción(es)")
        dl.addRow("Dibujar", self.vt_count)
        self.vt_draw = self._model_combo(DRAW_MODELS, "vt_draw")
        dl.addRow("IA para dibujar", self.vt_draw)
        self.vt_seed = QSpinBox()
        self.vt_seed.setRange(0, 2_000_000_000)
        self.vt_seed.setValue(int(self.settings.value("vt_seed", 1234)))
        dl.addRow("Semilla", self.vt_seed)
        self.stack2d.addWidget(desc)
        up = QWidget()
        ul = QVBoxLayout(up)
        ul.setContentsMargins(0, 4, 0, 0)
        ul.addWidget(self._note("De frente, de pecho para arriba, con los dos ojos y la boca a la vista y sin manos "
                                "delante de la cara. Anime, ilustración o chibi. El fondo se quita solo."))
        self.vt_image = FilePicker("Imagen del personaje", IMAGE_FILTER, preview=True, preview_h=170)
        ul.addWidget(self.vt_image)
        self.stack2d.addWidget(up)
        s1.addWidget(self.stack2d)
        f.addWidget(step1)

        step2 = QGroupBox("Paso 2 · Crear")
        s2 = QVBoxLayout(step2)
        self.card2d = self._card(["layers", "draw"])
        s2.addWidget(self.card2d)
        go = QPushButton("Crear mi VTuber 2D")
        go.setObjectName("primary")
        go.setMinimumHeight(44)
        go.clicked.connect(self.create_2d)
        self.btn_vt_rig = go
        s2.addWidget(go)
        self.status2d = QLabel("")
        self.status2d.setWordWrap(True)
        s2.addWidget(self.status2d)
        self.choices_box = QWidget()
        cb = QVBoxLayout(self.choices_box)
        cb.setContentsMargins(0, 0, 0, 0)
        cb.addWidget(self._note("Opciones que dibujó la IA. Haz clic en otra y pulsa «Usar esta opción» para "
                                "convertirla."))
        grid = QWidget()
        self.choices = QGridLayout(grid)
        self.choices.setContentsMargins(0, 0, 0, 0)
        cb.addWidget(grid)
        use = QPushButton("Usar esta opción")
        use.clicked.connect(self.run_rig2d)
        cb.addWidget(use)
        self.choices_box.hide()
        s2.addWidget(self.choices_box)
        self.btn_go_live = QPushButton("Siguiente: moverlo con mi cámara →")
        self.btn_go_live.clicked.connect(lambda: self.tabs.setCurrentIndex(2))
        self.btn_go_live.hide()
        s2.addWidget(self.btn_go_live)
        f.addWidget(step2)
        f.addWidget(self._note("Sin GPU: dibujar tarda 1-2 min y convertir ~30 s. Separa cara, ojos (blanco, iris y "
                               "pestañas), cejas, boca y pelo; la IA de relleno (LaMa) dibuja lo que quedaba tapado."))
        self._on_mode2d(0 if str(self.settings.value("vt_mode2d", "0")) == "0" else 1)
        return w

    def _on_mode2d(self, i: int):
        self.mode2d.button(i).setChecked(True)
        self.stack2d.setCurrentIndex(i)
        self.settings.setValue("vt_mode2d", str(i))
        if hasattr(self, "card2d"):
            self.card2d.set_groups(["layers", "draw"] if i == 0 else ["layers"])

    def _tab_3d(self) -> QWidget:
        from app.main import IMAGE_FILTER, FilePicker

        w = QWidget()
        f = QVBoxLayout(w)
        f.setSpacing(10)
        warn = QLabel("<b>Ojo:</b> un avatar 3D necesita el <b>cuerpo entero</b> del personaje en 3D. La imagen de "
                      "tu VTuber 2D (de pecho para arriba) no sirve para esto: aquí se crea un modelo nuevo.")
        warn.setWordWrap(True)
        warn.setTextFormat(Qt.RichText)
        f.addWidget(warn)
        step1 = QGroupBox("Paso 1 · ¿De dónde sale tu avatar?")
        s1 = QVBoxLayout(step1)
        modes, self.mode3d = self._mode_buttons(["Lo describo (la app hace todo)", "Tengo una imagen de cuerpo entero",
                                                 "Usar el modelo 3D abierto en Estudio"], self._on_mode3d, vertical=True)
        s1.addWidget(modes)
        self.stack3d = QStackedWidget()
        d = QWidget()
        dl = QVBoxLayout(d)
        dl.setContentsMargins(0, 4, 0, 0)
        self.vt_prompt3d = QPlainTextEdit(str(self.settings.value("vt_prompt3d", "")))
        self.vt_prompt3d.setPlaceholderText("Ej.: chica anime de pelo negro largo con mechas azules, sudadera negra, "
                                            "falda corta, botas")
        self.vt_prompt3d.setFixedHeight(80)
        dl.addWidget(self.vt_prompt3d)
        copy = QPushButton("Usar la descripción de mi VTuber 2D")
        copy.clicked.connect(lambda: self.vt_prompt3d.setPlainText(self.vt_prompt.toPlainText()))
        dl.addWidget(copy)
        self.stack3d.addWidget(d)
        im = QWidget()
        il = QVBoxLayout(im)
        il.setContentsMargins(0, 4, 0, 0)
        il.addWidget(self._note("De frente, de pies a cabeza, con los brazos un poco separados del cuerpo "
                                "(mejor en pose T)."))
        self.vt_body = FilePicker("Imagen de cuerpo entero", IMAGE_FILTER, preview=True, preview_h=170)
        il.addWidget(self.vt_body)
        self.stack3d.addWidget(im)
        m = QWidget()
        ml = QVBoxLayout(m)
        ml.setContentsMargins(0, 4, 0, 0)
        self.vt_model = QLabel("Modelo actual: ninguno")
        self.vt_model.setWordWrap(True)
        ml.addWidget(self.vt_model)
        ml.addWidget(self._note("Es el modelo que tienes abierto en «Estudio». Debe ser un personaje de cuerpo "
                                "entero, de frente y con los brazos separados."))
        gost = QPushButton("Ir al Estudio a crear o abrir uno")
        gost.clicked.connect(lambda: self.win.show_page("studio"))
        ml.addWidget(gost)
        self.stack3d.addWidget(m)
        s1.addWidget(self.stack3d)
        f.addWidget(step1)

        step2 = QGroupBox("Paso 2 · Datos del avatar")
        vf = QFormLayout(step2)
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
        f.addWidget(step2)

        step3 = QGroupBox("Paso 3 · Crear")
        s3 = QVBoxLayout(step3)
        self.card3d = self._card(["rig3d", "shape", "draw"])
        s3.addWidget(self.card3d)
        ai = QFormLayout()
        self.vt_shape = self._model_combo(SHAPE_MODELS, "vt_shape")
        ai.addRow("IA para el 3D", self.vt_shape)
        s3.addLayout(ai)
        self.cpu_note = QLabel("")
        self.cpu_note.setWordWrap(True)
        s3.addWidget(self.cpu_note)
        go = QPushButton("Crear mi avatar 3D (.vrm)")
        go.setObjectName("primary")
        go.setMinimumHeight(44)
        go.clicked.connect(self.create_3d)
        self.btn_vt_3d = go
        s3.addWidget(go)
        self.status3d = QLabel("")
        self.status3d.setWordWrap(True)
        s3.addWidget(self.status3d)
        f.addWidget(step3)

        other = QGroupBox("¿Ya tienes un .vrm?")
        ol = QVBoxLayout(other)
        ob = QPushButton("Abrir un .vrm y moverlo en vivo…")
        ob.clicked.connect(self.open_vrm)
        ol.addWidget(ob)
        f.addWidget(other)
        self._on_mode3d(int(self.settings.value("vt_mode3d", 0)))
        return w

    def _on_mode3d(self, i: int):
        self.mode3d.button(i).setChecked(True)
        self.stack3d.setCurrentIndex(i)
        self.settings.setValue("vt_mode3d", i)
        if hasattr(self, "card3d"):
            self.card3d.set_groups(["rig3d", "shape", "draw"] if i == 0 else ["rig3d", "shape"] if i == 1
                                   else ["rig3d"])

    def _tab_live(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        f.addRow(self._card(["live"]))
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

    # ------------------------------------------------------------------ requisitos
    def refresh_requirements(self):
        try:
            self.req = self.win.api.client.get(f"{self.win.server_url.rstrip('/')}/vtuber/check", timeout=15).json()
        except Exception:  # noqa: BLE001
            self.req = None
        for c in self.cards:
            c.refresh()
        gpu = bool(self.req and self.req.get("gpu"))
        self.cpu_note.setText(
            "<span style='color:#5ee6a8'>Con tu GPU: unos 3-6 minutos.</span>" if gpu else
            "<span style='color:#f5c86b'><b>Esta PC no tiene GPU NVIDIA:</b> el avatar 3D se hace con TripoSR en la "
            "CPU. Tarda 10-20 minutos y sale bastante más simple (cara borrosa). Para un avatar 3D bueno, créalo en "
            "la PC con la RTX. El VTuber 2D sí sale bien sin GPU.</span>")
        self.cpu_note.setTextFormat(Qt.RichText)

    def _blocked(self, card: ReqCard, what: str) -> bool:
        """Si falta algo, lo dice claro y ofrece ir a Requisitos. Devuelve True si no se puede seguir."""
        self.refresh_requirements()
        if self.req is None:
            QMessageBox.warning(self, "VTuber", "No responde el servidor de la app. Espera unos segundos a que "
                                                "arranque (abajo a la derecha) y vuelve a intentarlo.")
            return True
        miss = card.missing()
        if not miss:
            return False
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("VTuber")
        box.setText(f"Para {what} falta descargar:")
        box.setInformativeText("\n".join(f"•  {n}" for n in miss) + "\n\nEstán en la página Requisitos. Al "
                               "terminar la descarga vuelve aquí y pulsa el botón otra vez.")
        go = box.addButton("Ir a Requisitos", QMessageBox.AcceptRole)
        box.addButton("Cerrar", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is go:
            self.win.show_page("req")
        return True

    # ------------------------------------------------------------------ VTuber 2D
    def create_2d(self):
        if self.mode2d.checkedId() == 1:
            img = self.vt_image.path()
            if not img:
                QMessageBox.information(self, "VTuber", "Elige la imagen de tu personaje con el botón «…».")
                return
            if self._blocked(self.card2d, "convertir la imagen en VTuber 2D"):
                return
            job = self.win._submit("vtuber2d", {}, [img])
            if job:
                self.pending_rigs.add(job["id"])
                self._status2d("Separando en capas… (unos 20 s)")
            return
        prompt = self.vt_prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.information(self, "VTuber", "Escribe cómo es tu personaje: pelo, ojos, ropa, accesorios…")
            self.vt_prompt.setFocus()
            return
        if self._blocked(self.card2d, "dibujar tu personaje y convertirlo en VTuber 2D"):
            return
        if self._needs_gpu_blocked(self.vt_draw, DRAW_MODELS, "IA para dibujar"):
            return
        s = self.settings
        s.setValue("vt_prompt", prompt)
        s.setValue("vt_count", self.vt_count.value())
        job = self.win._submit("vtuber_character", {"prompt": prompt, "count": self.vt_count.value(),
                                                    "seed": self.vt_seed.value(),
                                                    "model": self.vt_draw.currentData()})
        if job:
            self.pending_chars[job["id"]] = True
            self.vt_seed.setValue(self.vt_seed.value() + self.vt_count.value())  # la próxima vez, otras caras
            s.setValue("vt_seed", self.vt_seed.value())
            self._status2d(f"Paso 1 de 2: dibujando tu personaje ({self.vt_count.value()} opción/es)…")

    def _job(self, what: str, text: str, ok: bool | None, pct: int | None):
        """Actualiza la tarjeta de estado del centro."""
        self.job_hide.stop()
        if ok is None:
            if not self.job_card.isVisible() or not self._job_t0:
                self._job_t0 = time.time()
            mins, secs = divmod(int(time.time() - self._job_t0), 60)
            self.job_title.setText(f"<b style='color:#c9c2ff'>⏳ Creando {what}…</b> "
                                   f"<span style='color:#8f88c2'>{mins}:{secs:02d}</span>")
            self.job_bar.show()
            if pct is None:
                self.job_bar.setRange(0, 0)  # animación mientras no hay porcentaje
            else:
                self.job_bar.setRange(0, 100)
                self.job_bar.setValue(pct)
        else:
            self._job_t0 = 0.0
            self.job_bar.hide()
            self.job_title.setText(f"<b style='color:#5ee6a8'>✓ {what[0].upper() + what[1:]} listo</b>" if ok else
                                   f"<b style='color:#ff7a90'>✗ No se pudo crear {what}</b>")
            if ok:
                self.job_hide.start(10000)
        self.job_text.setText(text)
        self.job_card.show()

    def _status2d(self, text: str, ok: bool | None = None, pct: int | None = None):
        if text:
            self._job("tu VTuber 2D", text, ok, pct)
        color = "#5ee6a8" if ok else "#ff7a90" if ok is False else "#c9c2ff"
        self.status2d.setText(f"<span style='color:{color}'>{text}</span>")
        busy = ok is None and bool(text)
        self.btn_vt_rig.setEnabled(not busy)
        self.btn_vt_rig.setText("Trabajando…" if busy else "Crear mi VTuber 2D")

    def _show_choices(self, job: dict):
        while self.choices.count():
            it = self.choices.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        keys = sorted(k for k in job.get("outputs", {}) if k.startswith("image"))
        first = None
        for i, key in enumerate(keys):
            try:
                data = self.win.api.client.get(self.win.api.file_url(job["outputs"][key]), timeout=20).content
            except Exception:  # noqa: BLE001
                continue
            pm = QPixmap()
            pm.loadFromData(data)
            b = ImageChoice(pm.scaled(118, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation), f"{job['id']}/{key}")
            b.clicked.connect(lambda _=False, b=b: setattr(self, "chosen_source", b.source))
            self.choices.addWidget(b, i // 3, i % 3)
            if first is None:
                first = b
                b.setChecked(True)
                self.chosen_source = b.source
        self.choices_box.setVisible(len(keys) > 1)

    def run_rig2d(self):
        if not self.chosen_source:
            return
        job = self.win._submit("vtuber2d", {"source": self.chosen_source})
        if job:
            self.pending_rigs.add(job["id"])
            self._status2d("Paso 2 de 2: separando en capas (ojos, boca, pelo…)…")

    # ------------------------------------------------------------------ avatar 3D
    def create_3d(self):
        mode = self.mode3d.checkedId()
        params, files = {}, []
        if mode == 0:
            prompt = self.vt_prompt3d.toPlainText().strip()
            if not prompt:
                QMessageBox.information(self, "VTuber", "Describe a tu personaje de cuerpo entero (pelo, ropa, "
                                                        "zapatos…).")
                self.vt_prompt3d.setFocus()
                return
            self.settings.setValue("vt_prompt3d", prompt)
            params["prompt"] = prompt
        elif mode == 1:
            img = self.vt_body.path()
            if not img:
                QMessageBox.information(self, "VTuber", "Elige una imagen de tu personaje de cuerpo entero.")
                return
            files = [img]
        else:
            if not (self.win.current_local or self.win.current_source):
                box = QMessageBox(self)
                box.setWindowTitle("VTuber")
                box.setIcon(QMessageBox.Information)
                box.setText("No hay ningún modelo 3D abierto.")
                box.setInformativeText("Crea uno en Estudio (Imagen o Texto → 3D) o ábrelo con «Abrir modelo…», "
                                       "y vuelve aquí. O elige «Lo describo» para que la app haga todo.")
                go = box.addButton("Ir al Estudio", QMessageBox.AcceptRole)
                desc = box.addButton("Mejor lo describo", QMessageBox.ActionRole)
                box.addButton("Cerrar", QMessageBox.RejectRole)
                box.exec()
                if box.clickedButton() is go:
                    self.win.show_page("studio")
                elif box.clickedButton() is desc:
                    self._on_mode3d(0)
                return
            src = self.win._source_params()
            params, files = src
            params["from_mesh"] = True
        if self._blocked(self.card3d, "crear el avatar 3D"):
            return
        if mode != 2 and self._needs_gpu_blocked(self.vt_shape, SHAPE_MODELS, "IA para el 3D"):
            return
        if not (self.req or {}).get("gpu") and mode != 2 and QMessageBox.question(
                self, "VTuber", "Esta PC no tiene GPU NVIDIA: el avatar 3D tardará 10-20 minutos y saldrá simple "
                "(cara borrosa). En la PC con la RTX sale mucho mejor.\n\n¿Crearlo igual aquí?") != QMessageBox.Yes:
            return
        w = self.win
        title = w.vt_title.text().strip() or "Avatar"
        s = self.settings
        s.setValue("vt_title", title)
        s.setValue("vt_author", w.vt_author.text().strip())
        s.setValue("vt_height", w.vt_height.value())
        s.setValue("vt_commercial", "true" if w.vt_commercial.isChecked() else "false")
        params.update(title=title, author=w.vt_author.text().strip(), height=w.vt_height.value(),
                      hair_chains=w.vt_hair.value(), commercial=w.vt_commercial.isChecked(),
                      seed=self.vt_seed.value(), shape=self.vt_shape.currentData())
        job = w._submit("vtuber3d", params, files)
        if job:
            self.pending_3d.add(job["id"])
            self._status3d("En cola…")

    def _status3d(self, text: str, ok: bool | None = None, pct: int | None = None):
        if text:
            self._job("tu avatar 3D", text, ok, pct)
        color = "#5ee6a8" if ok else "#ff7a90" if ok is False else "#c9c2ff"
        self.status3d.setText(f"<span style='color:{color}'>{text}</span>")
        busy = ok is None and bool(text)
        self.btn_vt_3d.setEnabled(not busy)
        self.btn_vt_3d.setText("Trabajando…" if busy else "Crear mi avatar 3D (.vrm)")

    def export_psd(self):
        it = self.models.currentItem()
        job = self.win.jobs.get(it.data(Qt.UserRole)) if it else None
        if not job or "rig" not in job.get("outputs", {}):
            QMessageBox.information(self, "VTuber", "Elige primero un VTuber 2D de «Mis VTubers».")
            return
        if "psd" in job["outputs"]:
            self._save_psd(job["outputs"]["psd"])
            return
        sub = self.win._submit("vtuber_psd", {"job": job["id"]})  # VTuber creado antes: se genera ahora
        if sub:
            self.pending_psd = sub["id"]
            self.win.statusBar().showMessage("Creando el PSD por capas…", 8000)

    def _save_psd(self, rel: str):
        start = Path(str(self.settings.value("vt_dir", Path.home() / "Documents"))) / "mi_vtuber_capas.psd"
        dest, _ = QFileDialog.getSaveFileName(self, "Guardar PSD por capas", str(start), "Photoshop (*.psd)")
        if not dest:
            return
        self.settings.setValue("vt_dir", str(Path(dest).parent))
        try:
            self.win.api.download(rel, Path(dest))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "VTuber", f"No se pudo guardar:\n{exc}")
            return
        self.win.statusBar().showMessage(f"PSD guardado en {dest}. Ábrelo en Live2D Cubism Editor o PSD2Live.", 15000)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(dest).parent)))

    def save_vrm(self):
        if not self.current_vrm_rel:
            return
        title = self.settings.value("vt_title", "Mi avatar")
        start = Path(str(self.settings.value("vt_dir", Path.home() / "Documents"))) / f"{title}.vrm"
        dest, _ = QFileDialog.getSaveFileName(self, "Guardar avatar VRM", str(start), "Avatar VRM (*.vrm)")
        if not dest:
            return
        self.settings.setValue("vt_dir", str(Path(dest).parent))
        try:
            self.win.api.download(self.current_vrm_rel, Path(dest))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "VTuber", f"No se pudo guardar:\n{exc}")
            return
        self.win.statusBar().showMessage(f"Avatar guardado en {dest}. Ábrelo en VSeeFace, Warudo o VNyan.", 15000)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(dest).parent)))

    # ------------------------------------------------------------------ trabajos
    def on_jobs(self, jobs: dict, prev: dict):
        """Lo llama la ventana principal cada vez que llega la lista de trabajos."""
        pj = jobs.get(self.pending_psd) if self.pending_psd else None
        if pj and pj["status"] in ("done", "error"):
            self.pending_psd = None
            if pj["status"] == "done":
                self._save_psd(pj["outputs"]["psd"])
            else:
                QMessageBox.warning(self, "VTuber", "No se pudo crear el PSD: " + (pj.get("error") or "")[:300])
        for jid in list(self.pending_chars) + list(self.pending_rigs) + list(self.pending_3d):
            j = jobs.get(jid)
            if not j:
                continue
            if j["status"] == "running":
                pct = int(j["progress"] * 100)
                msg = j.get("message") or ""
                if jid in self.pending_3d:
                    self._status3d(f"{pct}% · {msg}", pct=pct)
                elif jid in self.pending_chars:
                    self._status2d(f"Paso 1 de 2: dibujando… {pct}% · {msg}", pct=pct // 2)
                else:
                    self._status2d(f"Paso 2 de 2: separando en capas… {pct}% · {msg}", pct=50 + pct // 2)
            if j["status"] not in ("done", "error") or prev.get(jid, {}).get("status") == j["status"]:
                continue
            err = (j.get("message") or j.get("error") or "Error").strip().splitlines()[0]
            if jid in self.pending_chars:
                auto = self.pending_chars.pop(jid)
                if j["status"] == "done":
                    self._show_choices(j)
                    if auto:
                        self.run_rig2d()
                else:
                    self._status2d(f"No se pudo dibujar: {err}", False)
            elif jid in self.pending_rigs:
                self.pending_rigs.discard(jid)
                if j["status"] == "done":
                    self._status2d("¡Listo! Tu VTuber ya se mueve en el centro. Prueba las expresiones de abajo "
                                   "o muévelo con tu cámara.", True)
                    self.btn_go_live.show()
                    self._refresh_models(jobs, select=jid)
                else:
                    self._status2d(f"No se pudo convertir: {err}", False)
            elif jid in self.pending_3d:
                self.pending_3d.discard(jid)
                if j["status"] == "done":
                    self._status3d("¡Listo! Tu avatar 3D está en el centro. Pulsa «Guardar .vrm…» (derecha) para "
                                   "llevarlo a VSeeFace, Warudo o VNyan.", True)
                    self._refresh_models(jobs, select=jid)
                else:
                    self._status3d(f"No se pudo crear: {err}", False)
        mine = lambda d: {k for k, v in d.items() if v.get("kind") in ("vtuber2d",) + AVATAR_KINDS}  # noqa: E731
        if mine(jobs) != mine(prev) or any(jobs[k]["status"] != prev.get(k, {}).get("status") for k in mine(jobs)):
            self._refresh_models(jobs)

    def _refresh_models(self, jobs: dict, select: str | None = None):
        cur = select or (self.models.currentItem().data(Qt.UserRole) if self.models.currentItem() else None)
        self.models.blockSignals(True)
        self.models.clear()
        for j in sorted(jobs.values(), key=lambda j: -j["created"]):
            outs = j.get("outputs", {})
            if j["status"] != "done":
                continue
            when = time.strftime("%d/%m %H:%M", time.localtime(j["created"]))
            if j.get("kind") == "vtuber2d" and "rig" in outs:
                label = f"2D · {when}"
            elif j.get("kind") in AVATAR_KINDS and "vrm" in outs:
                label = f"3D · {(j.get('params') or {}).get('title') or 'Avatar'} · {when}"
            else:
                continue
            it = QListWidgetItem(label)
            it.setData(Qt.UserRole, j["id"])
            self.models.addItem(it)
            if j["id"] == cur:
                self.models.setCurrentItem(it)
        self.models.blockSignals(False)
        self.models_empty.setVisible(self.models.count() == 0)
        if select and self.models.currentItem():
            self._on_model_selected(self.models.currentItem())
        elif not self.current_rig and not self.current_vrm and self.models.count():
            self.models.setCurrentRow(0)  # al entrar, se abre el último creado

    def _on_model_selected(self, cur, _prev=None):
        if not cur:
            return
        job = self.win.jobs.get(cur.data(Qt.UserRole))
        if not job:
            return
        outs = job["outputs"]
        if "rig" in outs:
            self.load_rig(outs["rig"])
            prev = outs.get("preview")
        else:
            self.current_vrm_rel = outs["vrm"]
            self.load_vrm(self.win.api.file_url(outs["vrm"]))
            prev = outs.get("concept") or outs.get("image")
        self.preview.clear()
        self.preview.setVisible("rig" not in outs)
        if prev and "rig" not in outs:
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
        url = f"{base}/viewer/vtuber2d.html?rig={rig}&bg={quote(bg or self._bg_param())}"
        look = {k: v for k, v in self._look().items() if v not in (None, False)}
        return url + (f"&look={quote(json.dumps(look, separators=(',', ':')))}" if look else "")

    # ------------------------------------------------------------------ paleta
    def _look_key(self) -> str | None:
        return f"vt_look/{self.current_rig.split('/')[0]}" if self.current_rig else None

    def _look(self) -> dict:
        key = self._look_key()
        try:
            return json.loads(str(self.settings.value(key, "{}"))) if key else {}
        except ValueError:
            return {}

    def _on_look(self, look: dict):
        key = self._look_key()
        if not key or self.mode != "2d":
            return
        self.settings.setValue(key, json.dumps(look))
        self.view.run_js(f"window.vt && vt.setLook({json.dumps(look)})")

    def load_rig(self, rel: str):
        self.mode, self.current_rig, self.current_vrm = "2d", rel, None
        self.look_panel.set_look(self._look())
        self.btn_psd.show()
        self.look_scroll.show()
        self.look_hint.hide()
        self.btn_save_vrm.hide()
        self.btn_snapshot.show()
        self.view_label.setText(f"Modelo: VTuber 2D ({rel.split('/')[0]}) · rueda = zoom, arrastrar = mover")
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

    def load_vrm(self, url: str):
        self.mode, self.current_vrm, self.current_rig = "3d", url, None
        self.look_scroll.hide()
        self.look_hint.show()
        self.btn_psd.hide()
        self.btn_save_vrm.setVisible(bool(self.current_vrm_rel))
        self.btn_snapshot.hide()
        self.view_label.setText("Modelo: avatar 3D (.vrm) · en «En vivo» lo mueves con tu cámara")
        self.view.setUrl(QUrl(f"{self.win.server_url.rstrip('/')}/viewer/"))
        QTimer.singleShot(2500, lambda: self.view.run_js(
            f"window.loadModel && window.loadModel({json.dumps(url)}); setTimeout(()=>window.setLive && "
            f"window.setLive({'true' if self.tracking else 'false'}), 1500)"))

    def check_vrm_import(self, job: dict):
        if job["id"] == getattr(self, "_vrm_import", None):
            self._vrm_import = None
            mesh = job.get("outputs", {}).get("mesh")
            if mesh:
                self.current_vrm_rel = None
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
        if not (self.current_rig or self.current_vrm):
            self.win.statusBar().showMessage("Primero crea o elige un VTuber.", 5000)
            return
        if self.mode == "2d":
            self.view.run_js(f"window.vt && vt.setExpression({json.dumps(key)})")
        else:
            vrm = {"neutral": "", "alegre": "Joy", "enojado": "Angry", "triste": "Sorrow", "sorpresa": "Surprised",
                   "guino": "Blink_R", "dormido": "Blink"}[key]
            self.view.run_js(f"window.setExpression && window.setExpression({json.dumps(vrm)})")

    def _on_page_event(self, data: dict):
        if data.get("type") == "vtuber_ready":
            self._push_settings()
            self.look_panel.set_zones(bool(data.get("zones")))
        elif data.get("type") == "vtuber_expression":
            b = self.expr_btns.get(data.get("name"))
            if b:
                b.setChecked(True)
        elif data.get("type") == "vtuber_error":
            self.view_label.setText(f"No se pudo abrir el modelo: {data.get('message')}")

    def _snapshot(self):
        if self.mode != "2d" or not self.current_rig:
            QMessageBox.information(self, "VTuber", "Abre primero un VTuber 2D de «Mis VTubers».")
            return
        QDesktopServices.openUrl(QUrl(self.rig_url("transparent") + "&ui=1"))
        self.win.statusBar().showMessage("Se abrió en tu navegador: clic derecho → Guardar imagen como… "
                                         "(la imagen sale con fondo transparente).", 10000)

    def _open_folder(self):
        it = self.models.currentItem()
        if not it:
            QMessageBox.information(self, "VTuber", "Elige primero un modelo de la lista.")
            return
        from app.paths import DATA_DIR

        folder = DATA_DIR / "jobs" / it.data(Qt.UserRole)
        if (folder / "vtuber2d").exists():
            folder = folder / "vtuber2d"
        if folder.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        else:
            QMessageBox.information(self, "VTuber", "La carpeta está en la PC del servidor:\n" + str(folder))

    def copy_obs_link(self):
        if self.mode == "3d":
            QMessageBox.information(self, "VTuber", "El enlace para OBS es para VTubers 2D. Un avatar 3D (.vrm) "
                                                    "guárdalo con «Guardar .vrm…» y ábrelo en VSeeFace, Warudo o "
                                                    "VNyan, que ya se conectan con OBS.")
            return
        if not self.current_rig:
            QMessageBox.information(self, "VTuber", "Primero crea o elige un VTuber 2D de «Mis VTubers».")
            return
        url = self.rig_url("transparent" if self.vt_bg.currentData() in ("grid", "transparent") else None)
        QGuiApplication.clipboard().setText(url)
        self.win.statusBar().showMessage("Enlace copiado. En OBS: Fuente de navegador → pégalo en URL.", 10000)

    def open_external(self):
        if not self.current_rig:
            QMessageBox.information(self, "VTuber", "Primero crea o elige un VTuber 2D de «Mis VTubers».")
            return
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
        QTimer.singleShot(100, self.refresh_requirements)  # por si descargaste algo en Requisitos
