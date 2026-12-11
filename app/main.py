"""CRONO MODELADO 3D — app de escritorio (PySide6).

La UI habla con el servidor local por HTTP. Si el servidor es local y no
responde, la app lo arranca sola.
"""
from __future__ import annotations

import json
from urllib.parse import quote
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
from PySide6.QtCore import QSettings, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QProgressDialog, QPushButton, QSizePolicy, QSpinBox, QSplitter, QStackedWidget, QStatusBar,
    QScrollArea, QTabWidget, QToolBar, QToolButton, QVBoxLayout, QWidget, QWidgetAction, QMenu, QButtonGroup,
)

from app.paths import CPU_MARKER, CPU_PY, DATA_DIR, FROZEN, GPU_MARKER, ROOT, VENV_PY, asset  # noqa: E402  (fija CRONO3D_ROOT)
from app import components as comps  # noqa: E402
from app.downloads import DownloadManager, DownloadsPanel  # noqa: E402
from app.requirements_page import RequirementsPage  # noqa: E402
from app.fx import GlowFilter, TipFilter, set_tip  # noqa: E402
from app.theme import DEFAULT_THEME, THEMES, palette, stylesheet  # noqa: E402
from app.tips import TIPS  # noqa: E402

APP_NAME = "CRONO MODELADO 3D"
DL_ICON = "⬇︎"  # flecha de descarga en estilo texto (no emoji)

KIND_LABEL = {
    "import": "Importar",
    "image_to_3d": "Imagen → 3D",
    "text_to_3d": "Texto → 3D",
    "texture": "Texturizar",
    "texture_upscale": "Mejorar textura",
    "upres": "High poly",
    "remesh": "Remesh",
    "gameready": "Game-ready",
    "bake": "Horneado PBR",
    "parts": "Partes",
    "rig": "Rig",
    "vtuber": "Avatar VTuber",
    "vtuber2d": "VTuber 2D",
    "vtuber_character": "Personaje VTuber",
    "vtuber3d": "Avatar VTuber 3D",
    "vtuber_psd": "PSD del VTuber",
    "export": "Exportar",
    "print3d": "Impresión 3D",
    "uv": "Smart UV",
    "transform": "Transformar",
    "edit": "Editado",
    "mocap": "Movimiento de video",
}
STATUS_KEY = {"queued": "muted", "running": "warn", "done": "ok", "error": "err"}
# Pasos del estudio: cada uno agrupa herramientas (índices de self.tabs). Así el flujo se lee en orden.
STEPS = [
    ("crear", "✨", "Crear", [(0, "🖼  Imagen"), (1, "✍  Texto")]),
    ("mejorar", "💎", "Mejorar", [(2, "🎨  Textura"), (3, "🔷  Malla"), (4, "🎮  Juego")]),
    ("animar", "🦴", "Animar", [(5, "🦴  Esqueleto y animación")]),
    ("salida", "🚀", "Exportar", [(6, "📦  Exportar"), (7, "🖨  Imprimir 3D")]),
]
GALLERY_FILTERS = [("all", "Todo"), ("3d", "3D"), ("vtuber", "VTuber"), ("active", "En curso")]
# Cabecera de cada pestaña: (etiqueta pequeña, título, descripción).
TAB_INFO = {
    "image": ("IMAGEN A 3D", "De una imagen a un modelo", "Sube una foto o dibujo y la IA crea la malla con textura."),
    "text": ("TEXTO A 3D", "Describe y genera", "Escribe lo que imaginas; se crea un concepto y luego el modelo."),
    "texture": ("TEXTURA", "Pinta y mejora", "Texturiza el modelo actual y súbelo a 4K u 8K con mapas PBR."),
    "remesh": ("OPTIMIZAR Y DETALLAR", "Remesh, retopología y high poly",
               "Baja polígonos para el juego, rehaz la malla en quads o sube un low poly a high poly."),
    "game": ("LISTO PARA EL JUEGO", "Game-ready en un clic",
             "Limpia, abre o vacía, centra, escala, crea LODs y hornea un low poly con texturas PBR."),
    "rig": ("ESQUELETO", "Rig y animación", "Humanoides, animales, aves, serpientes, peces, arañas, insectos o dragones."),
    "export": ("EXPORTAR", "Lleva tu modelo al motor", "GLB, OBJ, FBX, .blend o un paquete que se importa solo en UE5."),
    "print": ("IMPRESIÓN 3D", "Listo para tu impresora",
              "Revisa huecos, paredes finas y voladizos, y exporta STL o 3MF en milímetros."),
}
IMAGE_FILTER = "Imágenes (*.png *.jpg *.jpeg *.webp)"
VIDEO_FILTER = "Videos (*.mp4 *.mov *.avi *.mkv *.webm *.m4v *.wmv)"
MESH_FILTER = "Modelos 3D (*.glb *.gltf *.obj *.fbx *.ply)"


class Api:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.client = httpx.Client(timeout=httpx.Timeout(10.0, read=60.0))

    def health(self) -> dict:
        return self.client.get(f"{self.base}/health", timeout=2.0).json()

    def jobs(self) -> list[dict]:
        return self.client.get(f"{self.base}/jobs", timeout=3.0).json()

    def submit(self, kind: str, params: dict, files: list[Path] | None = None) -> dict:
        handles = [("files", (p.name, p.open("rb"))) for p in (files or [])]
        try:
            r = self.client.post(f"{self.base}/jobs", data={"kind": kind, "params": json.dumps(params)},
                                 files=handles or None)
        finally:
            for _, (_, fh) in handles:
                fh.close()
        if r.status_code >= 400:
            raise RuntimeError(r.text)
        return r.json()

    def file_url(self, rel: str) -> str:
        return f"{self.base}/files/{rel}"

    def download(self, rel: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self.client.stream("GET", self.file_url(rel)) as r:
            r.raise_for_status()
            with dest.open("wb") as fh:
                for chunk in r.iter_bytes():
                    fh.write(chunk)
        return dest


class Poller(QThread):
    """Consulta el servidor en segundo plano para no congelar la UI."""

    jobs_ready = Signal(list)
    health_ready = Signal(dict)
    failed = Signal(str)

    def __init__(self, api: Api):
        super().__init__()
        self.api = api
        self._stop = False
        self._tick = 0
        self._healthy = False

    def run(self):
        while not self._stop:
            try:
                if not self._healthy or self._tick % 10 == 0:
                    self.health_ready.emit(self.api.health())
                    self._healthy = True
                self.jobs_ready.emit(self.api.jobs())
            except Exception as exc:  # noqa: BLE001
                self._healthy = False
                self.failed.emit(str(exc))
            self._tick += 1
            for _ in range(10):
                if self._stop:
                    return
                time.sleep(0.1)

    def stop(self):
        self._stop = True


class ResponsiveRow(QWidget):
    """Pone los widgets en columnas según el ancho disponible: 3 lado a lado, o uno bajo otro."""

    def __init__(self, widgets: list[QWidget], min_width: int = 140):
        super().__init__()
        self._items, self._min_w, self._cols = widgets, min_width, 0
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(8)
        self._relayout(len(widgets))

    def _relayout(self, cols: int) -> None:
        if cols == self._cols:
            return
        self._cols = cols
        for w in self._items:
            self._grid.removeWidget(w)
        for i, w in enumerate(self._items):
            self._grid.addWidget(w, i // cols, i % cols)
        for c in range(len(self._items)):
            self._grid.setColumnStretch(c, 1 if c < cols else 0)

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self._relayout(max(1, min(len(self._items), e.size().width() // self._min_w)))


class FilePicker(QWidget):
    def __init__(self, caption: str, flt: str, preview: bool = False, preview_h: int = 180,
                 compact: bool = False):
        super().__init__()
        self.preview_h = preview_h
        self.caption, self.flt = caption, flt
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(caption)
        if compact:  # sólo un botón con el nombre y otro para quitar; la ruta va en el tooltip
            self.edit.hide()
            btn = QPushButton(caption)
            btn.setMinimumWidth(40)  # que el texto se recorte antes que ensanchar el panel
            clear = QPushButton("x")
            clear.setFixedWidth(28)
            clear.setStyleSheet("padding:0px;")
            clear.setToolTip("Quitar esta vista")
            clear.clicked.connect(self.edit.clear)
            row.addWidget(btn, 1)
            row.addWidget(clear)
            self.edit.textChanged.connect(lambda t: btn.setToolTip(t))
        else:
            btn = QPushButton("…")
            btn.setFixedWidth(42)
            row.addWidget(self.edit)
            row.addWidget(btn)
        btn.clicked.connect(self.pick)
        lay.addLayout(row)
        self.preview = None
        if preview:
            self.preview = QLabel("Sin imagen")
            self.preview.setAlignment(Qt.AlignCenter)
            self.preview.setFixedHeight(preview_h)
            # La imagen no debe imponer su ancho: si no, el panel no puede encogerse.
            self.preview.setMinimumWidth(1)
            self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            self.preview.setStyleSheet("border:1px dashed rgba(140,120,255,0.35); border-radius:12px;"
                                       " color:#8b84bd; background:rgba(255,255,255,0.02);")
            lay.addWidget(self.preview)
        self.edit.textChanged.connect(self._update_preview)
        self.setMinimumWidth(0)

    def pick(self):
        path, _ = QFileDialog.getOpenFileName(self, self.caption, "", self.flt)
        if path:
            self.edit.setText(path)

    def _update_preview(self, text: str):
        if self.preview is None:
            return
        pm = QPixmap(text)
        if pm.isNull():
            self.preview.setText("Sin imagen")
            self.preview.setPixmap(QPixmap())
        else:
            self.preview.setPixmap(pm.scaled(self.preview.width() - 4, self.preview_h - 4, Qt.KeepAspectRatio,
                                             Qt.SmoothTransformation))

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        if self.preview is not None and self.edit.text():
            self._update_preview(self.edit.text())

    def path(self) -> Path | None:
        t = self.edit.text().strip().strip('"')
        return Path(t) if t and Path(t).exists() else None


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 900)
        self.settings = QSettings("CRONO", "Modelado3D")
        self.server_url = self.settings.value("server_url", "http://127.0.0.1:8765")
        self.api = Api(self.server_url)
        self.server_proc: subprocess.Popen | None = None
        self.jobs: dict[str, dict] = {}
        self.current_source: str | None = None  # "<job_id>/<salida>"
        self.current_local: Path | None = None  # modelo abierto desde disco
        self.pending_downloads: dict[str, Path] = {}
        self.pending_vrm: dict[str, Path] = {}  # trabajo VTuber -> dónde guardar el .vrm
        self.pending_print: dict[str, Path] = {}  # trabajo de impresión 3D -> carpeta de destino
        self.viewer_ready = False
        self.theme_name = self.settings.value("theme", DEFAULT_THEME)
        if self.theme_name not in THEMES:
            self.theme_name = DEFAULT_THEME
        self.inproc_server = None
        self.inproc_thread = None
        self._env_just_installed = False

        self.dl = DownloadManager(token_getter=lambda: self.settings.value("hf_token", "") or "")
        self.dl.on_finished = self._on_download_finished  # se llama desde un hilo
        self.dl_panel = DownloadsPanel(self.dl, self)

        app = QApplication.instance()
        if not hasattr(app, "_crono_tips"):
            app._crono_tips = TipFilter(app)
        self.tip_filter = app._crono_tips
        self.glows: list[GlowFilter] = []
        self._busy_state = None

        self._build_toolbar()
        self._build_ui()
        self.setStatusBar(QStatusBar())
        self._apply_tips()
        self.apply_theme(self.theme_name)
        self._ensure_server()
        self._start_poller()

        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._ui_tick)
        self.ui_timer.start(500)

        first = not self.settings.value("first_run_done", False, type=bool)
        self.show_page("req" if first or self.req_page.missing_essentials() else "studio")
        self.settings.setValue("first_run_done", True)

    # ------------------------------------------------------------ servidor
    def _is_local(self) -> bool:
        return any(h in self.server_url for h in ("127.0.0.1", "localhost"))

    def _ensure_server(self):
        try:
            self.api.health()
            return
        except Exception:
            pass
        if not self._is_local():
            self.statusBar().showMessage(f"No responde el servidor remoto {self.server_url}")
            return
        self._start_local_server()

    def _start_local_server(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        # El servidor corre con el entorno que tiene el motor de IA, también al abrir la app con
        # «Iniciar CRONO 3D.bat» (.venv sin torch): si no, todo saldría como «falta» aunque esté descargado.
        if VENV_PY.exists() and GPU_MARKER.exists():
            cmd = [str(VENV_PY), "-m", "server.main"]  # motor de IA instalado
        elif CPU_PY.exists() and CPU_MARKER.exists():
            cmd = [str(CPU_PY), "-m", "server.main"]  # motor de IA en CPU (sin NVIDIA)
        elif not FROZEN:
            cmd = [sys.executable, "-m", "server.main"]
        else:
            cmd = None
        if cmd:
            self.server_log = (DATA_DIR / "server.log").open("a", encoding="utf-8")
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            self.server_proc = subprocess.Popen(
                cmd, cwd=str(ROOT), stdout=self.server_log, stderr=subprocess.STDOUT, creationflags=flags,
            )
        else:
            # Exe sin motor de IA: servidor dentro de la app, en modo simulado.
            import threading

            import uvicorn

            from server import config as srv_config
            from server.main import app as srv_app

            cfg = uvicorn.Config(srv_app, host=srv_config.HOST, port=srv_config.PORT,
                                 log_level="warning", log_config=None)
            self.inproc_server = uvicorn.Server(cfg)
            self.inproc_thread = threading.Thread(target=self.inproc_server.run, daemon=True)
            self.inproc_thread.start()
        self.statusBar().showMessage("Arrancando servidor local…")

    def _stop_local_server(self):
        if self.server_proc and self.server_proc.poll() is None:
            if os.name == "nt":
                # El python.exe de un venv es un lanzador que abre el intérprete real como hijo:
                # terminate() sólo cerraba el lanzador y el servidor se quedaba vivo con el puerto.
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.server_proc.pid)],
                               capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                self.server_proc.terminate()
            try:
                self.server_proc.wait(5)
            except Exception:
                self.server_proc.kill()
        self.server_proc = None
        if self.inproc_server:
            self.inproc_server.should_exit = True
            if self.inproc_thread:
                self.inproc_thread.join(5)
        self.inproc_server = self.inproc_thread = None

    def restart_server(self):
        self._stop_local_server()
        self.viewer_ready = False
        self._start_local_server()

    def _start_poller(self):
        self.poller = Poller(self.api)
        self.poller.jobs_ready.connect(self._on_jobs)
        self.poller.health_ready.connect(self._on_health)
        self.poller.failed.connect(self._on_poll_failed)
        self.poller.start()

    def _on_poll_failed(self, err):
        self.backend_label.setText("● Sin conexión")
        proc = self.server_proc
        if proc is not None and proc.poll() is not None and not getattr(self, "_server_down_reported", False):
            self._server_down_reported = True
            from app import crash

            crash.show_error(
                "El servidor de IA se detuvo",
                f"El proceso del servidor terminó con código {proc.returncode}. Los trabajos en curso se perdieron; "
                "usa «Reiniciar servidor» o vuelve a abrir la app.",
                f"Código de salida: {proc.returncode}" + chr(10) + f"Error de conexión: {err}",
                {"Últimas líneas del servidor (server.log)": crash.tail(DATA_DIR / "server.log", 80)},
                kind="servidor", parent=self)

    # ---------------------------------------------------------------- UI
    def _build_toolbar(self):
        tb = QToolBar("Principal")
        tb.setMovable(False)
        self.addToolBar(tb)
        brand = QLabel()
        brand.setObjectName("brand")
        tb.addWidget(brand)
        self.btn_studio = QToolButton()
        self.btn_studio.setText("🧊  Estudio 3D")
        self.btn_studio.setCheckable(True)
        self.btn_studio.clicked.connect(lambda: self.show_page("studio"))
        self.btn_req = QToolButton()
        self.btn_req.setText("🧰  Requisitos")
        self.btn_req.setCheckable(True)
        self.btn_req.clicked.connect(lambda: self.show_page("req"))
        self.btn_vtuber = QToolButton()
        self.btn_vtuber.setText("🎭  VTuber")
        self.btn_vtuber.setCheckable(True)
        self.btn_vtuber.clicked.connect(lambda: self.show_page("vtuber"))
        tb.addWidget(self.btn_studio)
        tb.addWidget(self.btn_vtuber)
        tb.addWidget(self.btn_req)
        tb.addSeparator()
        self.act_open = QAction("📂  Abrir modelo…", self)
        self.act_open.triggered.connect(self.open_local_model)
        tb.addAction(self.act_open)
        self.act_open_widget = tb.widgetForAction(self.act_open)
        self.act_claude = QAction("✳  Conectar con Claude", self)
        self.act_claude.triggered.connect(self.show_claude_connect)
        tb.addAction(self.act_claude)
        self.act_claude_widget = tb.widgetForAction(self.act_claude)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        spacer.setStyleSheet("background:transparent;")
        tb.addWidget(spacer)

        self.backend_label = QLabel("Conectando…")
        self.backend_label.setObjectName("chip")
        tb.addWidget(self.backend_label)
        # Ajustes poco usados (servidor y tema) en un menú, para que la barra respire.
        self.url_edit = QLineEdit(self.server_url)
        self.url_edit.setFixedWidth(220)
        self.url_edit.editingFinished.connect(self._change_server)
        self.theme_combo = QComboBox()
        for key, th in THEMES.items():
            self.theme_combo.addItem(th["label"], key)
        self.theme_combo.setCurrentIndex(max(0, self.theme_combo.findData(self.theme_name)))
        self.theme_combo.currentIndexChanged.connect(
            lambda: self.apply_theme(self.theme_combo.currentData()))
        menu = QMenu(self)
        box = QWidget()
        bl = QFormLayout(box)
        bl.setContentsMargins(12, 10, 12, 10)
        bl.addRow("Servidor", self.url_edit)
        bl.addRow("Tema", self.theme_combo)
        wa = QWidgetAction(menu)
        wa.setDefaultWidget(box)
        menu.addAction(wa)
        self.btn_settings = QToolButton()
        self.btn_settings.setText("⚙")
        self.btn_settings.setToolTip("Ajustes: servidor y tema")
        self.btn_settings.setPopupMode(QToolButton.InstantPopup)
        self.btn_settings.setMenu(menu)
        self.btn_settings.setObjectName("iconBtn")
        tb.addWidget(self.btn_settings)
        self.btn_dl = QToolButton()
        self.btn_dl.setObjectName("downloads")
        self.btn_dl.setText(DL_ICON)
        self.btn_dl.setMinimumWidth(44)
        self.btn_dl.clicked.connect(self.show_downloads)
        tb.addWidget(self.btn_dl)

    def show_page(self, name: str):
        self.stack.setCurrentWidget({"req": self.req_page, "vtuber": self.vt_page}.get(name, self.studio))
        self.btn_req.setChecked(name == "req")
        self.btn_vtuber.setChecked(name == "vtuber")
        self.btn_studio.setChecked(name not in ("req", "vtuber"))

    def _on_viewer_crashed(self, code: int):
        self.statusBar().showMessage("El visor 3D se cerró (controlador de vídeo); la app sigue bien.", 10000)
        if self.view.crash_count <= 2:
            # Reabrir solo, sin volver a cargar el modelo que lo tumbó.
            QTimer.singleShot(1500, lambda: self.view.restart())

    def show_claude_connect(self):
        from app.claude_connect import ConnectDialog

        ConnectDialog(self).exec()

    def show_downloads(self):
        self.dl_panel.refresh()
        self.dl_panel.show()
        self.dl_panel.raise_()
        self.dl_panel.activateWindow()

    def apply_theme(self, name: str):
        self.theme_name = name if name in THEMES else DEFAULT_THEME
        self.settings.setValue("theme", self.theme_name)
        app = QApplication.instance()
        app.setStyleSheet(stylesheet(self.theme_name))
        p = palette(self.theme_name)
        brand = self.findChild(QLabel, "brand")
        brand.setText(f"&nbsp;&nbsp;<span style='color:{p['accent']}'>CRONO</span>"
                      f"<span style='color:{p['accent2']}'>&nbsp;3D</span>&nbsp;&nbsp;")
        brand.setStyleSheet("font-size:14pt; font-weight:800; letter-spacing:3px;")
        self.tip_filter.card.set_colors(p)
        for g in self.glows:
            g.set_color(p["accent3"])
        self._viewer_theme()
        if getattr(self.req_page, "checks", None):
            self.req_page._render_checks()

    def _resend_busy(self):
        self._busy_state = None
        self._update_viewer_busy()

    def _viewer_theme(self):
        p = palette(self.theme_name)
        js = json.dumps({k: p[k] for k in ("viewer_bg", "grid1", "grid2", "accent", "accent2", "text")})
        self.view.set_background(QColor(p["viewer_bg"]))
        self.view.run_js(f"window.setTheme && window.setTheme({js})")

    def _ui_tick(self):
        n, prog = self.dl.summary()
        self.btn_dl.setText(f"{DL_ICON}  {n} · {prog * 100:.0f}%" if n else DL_ICON)
        if self.btn_dl.property("active") != bool(n):
            self.btn_dl.setProperty("active", bool(n))
            self.btn_dl.style().unpolish(self.btn_dl)
            self.btn_dl.style().polish(self.btn_dl)
        if self._env_just_installed:
            self._env_just_installed = False
            if self._is_local() and QMessageBox.question(
                    self, APP_NAME, "El motor de IA quedó instalado. ¿Reiniciar el servidor para usar la GPU?"
            ) == QMessageBox.Yes:
                self.restart_server()

    def _on_download_finished(self, task):
        # Hilo de trabajo: sólo marcar banderas; la UI las lee en _ui_tick.
        if task.comp.id == "env" and task.status == "completado":
            self._env_just_installed = True

    def _build_ui(self):
        self.stack = QStackedWidget()
        self.req_page = RequirementsPage(self.dl, self.settings, lambda: self.theme_name)
        self.req_page.continue_clicked.connect(lambda: self.show_page("studio"))
        self.req_page.open_downloads.connect(self.show_downloads)
        self.req_page.profile_changed.connect(self.restart_server)
        self.req_page.relocate_models.connect(self._relocate_models)
        split = QSplitter(Qt.Horizontal)
        self.studio = split

        # Izquierda: herramientas
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(290)
        self.tabs.tabBar().hide()   # se navega con los pasos de arriba
        self.tabs.addTab(self._page(self._tab_image(), *TAB_INFO["image"]), "Imagen")
        self.tabs.addTab(self._page(self._tab_text(), *TAB_INFO["text"]), "Texto")
        self.tabs.addTab(self._page(self._tab_texture(), *TAB_INFO["texture"]), "Textura")
        self.tabs.addTab(self._page(self._tab_remesh(), *TAB_INFO["remesh"]), "Remesh")
        self.tabs.addTab(self._page(self._tab_game(), *TAB_INFO["game"]), "Juego")
        self.tabs.addTab(self._page(self._tab_rig(), *TAB_INFO["rig"]), "Rig")
        self.tabs.addTab(self._page(self._tab_export(), *TAB_INFO["export"]), "Exportar")
        self.tabs.addTab(self._page(self._tab_print(), *TAB_INFO["print"]), "Imprimir 3D")

        # Centro: visor
        # El visor corre en otro proceso: si el controlador de vídeo falla, la app no se cierra.
        from app.viewer_host import RemoteViewer

        self.view = RemoteViewer()
        self.view.set_background(QColor(palette(self.theme_name)["viewer_bg"]))
        self.view.crashed.connect(self._on_viewer_crashed)
        self.view.pageEvent.connect(self._on_viewer_event)
        self.view.loadFinished.connect(lambda ok: ok and (self._viewer_theme(), self._resend_busy()))
        self.view.setHtml("<body style='background:transparent;color:#8f88c2;font:14px Segoe UI;"
                          "display:flex;align-items:center;justify-content:center;height:95vh'>"
                          "Conectando con el servidor…</body>")

        center = QWidget()
        cl = QVBoxLayout(center)
        cl.setContentsMargins(4, 10, 4, 4)
        cl.setSpacing(6)
        self.current_label = QLabel("Modelo actual: ninguno")
        self.current_label.setObjectName("chip")
        self._center_bar = QHBoxLayout()
        self._center_bar.setSpacing(6)
        self._center_bar.addWidget(self.current_label, 0, Qt.AlignLeft)
        self._center_bar.addStretch(1)
        cl.addLayout(self._center_bar)
        cl.addWidget(self.view, 1)

        # Derecha: historial
        right = QWidget()
        right.setObjectName("pane")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(14, 14, 14, 14)
        rl.setSpacing(10)
        kick = QLabel("MIS CREACIONES")
        kick.setObjectName("kicker")
        rl.addWidget(kick)
        hrow = QHBoxLayout()
        head = QLabel("Recientes")
        head.setObjectName("paneTitle")
        hrow.addWidget(head)
        hrow.addStretch(1)
        self.gallery_count = QLabel("")
        self.gallery_count.setObjectName("chip")
        hrow.addWidget(self.gallery_count)
        rl.addLayout(hrow)
        frow = QHBoxLayout()
        frow.setSpacing(4)
        self.gallery_filter = "all"
        self.filter_group = QButtonGroup(self)
        for key, label in GALLERY_FILTERS:
            b = QPushButton(label)
            b.setObjectName("chip")
            b.setCheckable(True)
            b.setChecked(key == "all")
            b.clicked.connect(lambda _=False, k=key: self._set_gallery_filter(k))
            self.filter_group.addButton(b)
            frow.addWidget(b)
        frow.addStretch(1)
        rl.addLayout(frow)
        from app.job_cards import ThumbCache, make_gallery

        self.thumbs = ThumbCache(lambda: self.server_url, self)
        self.job_list = make_gallery(self.thumbs, lambda: palette(self.theme_name), KIND_LABEL)
        self.job_list.setSelectionMode(QListWidget.ExtendedSelection)  # Ctrl/Shift para comparar
        self.job_list.currentItemChanged.connect(self._on_job_selected)
        self.job_list.itemDoubleClicked.connect(lambda _it: self._use_selected())
        rl.addWidget(self.job_list, 1)
        self.gallery_empty = QLabel("Aún no hay creaciones aquí.\nEmpieza en «Crear» a la izquierda: sube una imagen "
                                    "o describe lo que imaginas.")
        self.gallery_empty.setObjectName("muted")
        self.gallery_empty.setAlignment(Qt.AlignCenter)
        self.gallery_empty.setWordWrap(True)
        self.gallery_empty.hide()
        rl.addWidget(self.gallery_empty, 1)
        # Detalle de la creación elegida
        card = QFrame()
        card.setObjectName("subPanel")
        dl = QVBoxLayout(card)
        dl.setContentsMargins(12, 10, 12, 12)
        dl.setSpacing(6)
        self.detail_title = QLabel("Elige una creación")
        self.detail_title.setObjectName("detailTitle")
        dl.addWidget(self.detail_title)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        dl.addWidget(self.progress)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setObjectName("detail")
        self.detail.setFixedHeight(86)
        dl.addWidget(self.detail)
        btns = QHBoxLayout()
        btns.setSpacing(6)
        self.btn_use = QPushButton("✓ Usar")
        self.btn_use.setObjectName("primarySmall")
        self.btn_use.clicked.connect(self._use_selected)
        self.btn_folder = QPushButton("📁")
        self.btn_folder.setToolTip("Abrir carpeta")
        self.btn_folder.setFixedWidth(38)
        self.btn_folder.clicked.connect(self._open_job_folder)
        self.btn_compare = QPushButton("⇆ Comparar")
        self.btn_compare.setStyleSheet("padding:8px 6px;")
        self.btn_compare.clicked.connect(self._toggle_compare)
        btns.addWidget(self.btn_use, 1)
        btns.addWidget(self.btn_compare, 1)
        btns.addWidget(self.btn_folder)
        dl.addLayout(btns)
        rl.addWidget(card)
        self._comparing = False
        self._current_url = ""
        right.setMinimumWidth(250)

        left = QWidget()
        left.setObjectName("pane")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(12, 14, 12, 10)
        ll.setSpacing(8)
        ll.addWidget(self._build_steps())
        ll.addWidget(self.tabs, 1)
        for pane in (left, right):
            pane.setAttribute(Qt.WA_StyledBackground, True)
        outer = QWidget()
        ol = QHBoxLayout(outer)
        ol.setContentsMargins(8, 8, 8, 4)
        split.addWidget(left)
        split.addWidget(center)
        split.addWidget(right)
        from app.layout import SplitFitter, pane_toggle

        # Columnas proporcionales a la ventana; el visor se queda con todo lo que sobra.
        self.split_fit = SplitFitter(split)
        self._center_bar.insertWidget(0, pane_toggle(self.split_fit, 0, "◀ Herramientas", "▶ Herramientas",
                                                     "Plegar o mostrar las herramientas"))
        self._center_bar.addWidget(pane_toggle(self.split_fit, 2, "Creaciones ▶", "◀ Creaciones",
                                               "Plegar o mostrar tus creaciones"))
        ol.addWidget(split)
        self.studio = outer
        self.stack.addWidget(outer)
        self.stack.addWidget(self.req_page)
        from app.vtuber_page import VtuberPage

        self.vt_page = VtuberPage(self)
        self.stack.addWidget(self.vt_page)
        self.setCentralWidget(self.stack)

    def _build_steps(self) -> QWidget:
        """Pasos (Crear → Mejorar → Animar → Exportar) y, debajo, las herramientas del paso elegido."""
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.step_btns: dict[str, QPushButton] = {}
        self.step_group = QButtonGroup(self)
        for n, (key, icon, label, _tools) in enumerate(STEPS, 1):
            b = QPushButton(f"{icon}\n{label}")
            b.setToolTip(f"Paso {n}: {label}")
            b.setObjectName("step")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=key: self.show_step(k))
            self.step_group.addButton(b)
            self.step_btns[key] = b
            row.addWidget(b)
        lay.addLayout(row)
        self.tool_row = QHBoxLayout()
        self.tool_row.setSpacing(6)
        self.tool_btns: dict[int, QPushButton] = {}
        self.tool_group = QButtonGroup(self)
        for key, _icon, _label, tools in STEPS:
            for idx, text in tools:
                b = QPushButton(text)
                b.setObjectName("chip")
                b.setCheckable(True)
                b.clicked.connect(lambda _=False, i=idx: self.tabs.setCurrentIndex(i))
                b.setProperty("step", key)
                self.tool_group.addButton(b)
                self.tool_btns[idx] = b
                self.tool_row.addWidget(b)
        self.tool_row.addStretch(1)
        lay.addLayout(self.tool_row)
        self.tabs.currentChanged.connect(self._sync_steps)
        QTimer.singleShot(0, lambda: self._sync_steps(self.tabs.currentIndex()))
        return w

    def show_step(self, key: str):
        first = next(t[0][0] for k, _i, _l, t in STEPS if k == key)
        cur = self.tabs.currentIndex()
        if not any(i == cur for k, _i, _l, t in STEPS if k == key for i, _ in t):
            self.tabs.setCurrentIndex(first)
        self._sync_steps(self.tabs.currentIndex())

    def _sync_steps(self, idx: int):
        step = next((k for k, _i, _l, t in STEPS if any(i == idx for i, _ in t)), "crear")
        self.step_btns[step].setChecked(True)
        for i, b in self.tool_btns.items():
            b.setVisible(b.property("step") == step)
            b.setChecked(i == idx)

    def _set_gallery_filter(self, key: str):
        self.gallery_filter = key
        self._fill_gallery()

    def _gallery_jobs(self) -> list[dict]:
        from app.job_cards import FAMILY

        f = getattr(self, "gallery_filter", "all")
        out = []
        for j in self.jobs.values():
            if f == "active" and j["status"] not in ("queued", "running"):
                continue
            if f in ("3d", "vtuber") and FAMILY.get(j["kind"], "3d" if "mesh" in (j.get("outputs") or {}) else "tool") != f:
                continue
            out.append(j)
        return out

    def _fill_gallery(self, follow: str | None = None, selected: str | None = None, multi: set | None = None):
        """Rellena la galería sin perder el desplazamiento ni la selección."""
        from app.job_cards import ROLE_JOB

        jobs = self._gallery_jobs()
        lw = self.job_list
        ids = [j["id"] for j in jobs]
        same = [lw.item(i).data(Qt.UserRole) for i in range(lw.count())] == ids
        if selected is None and lw.currentItem():
            selected = lw.currentItem().data(Qt.UserRole)
        multi = multi if multi is not None else {it.data(Qt.UserRole) for it in lw.selectedItems()}
        lw.blockSignals(True)
        if same:
            for i, j in enumerate(jobs):
                lw.item(i).setData(ROLE_JOB, j)
        else:
            scroll = lw.verticalScrollBar().value()
            lw.clear()
            for j in jobs:
                it = QListWidgetItem()
                it.setData(Qt.UserRole, j["id"])
                it.setData(ROLE_JOB, j)
                lw.addItem(it)
            want = follow or selected
            for i in range(lw.count()):
                it = lw.item(i)
                jid = it.data(Qt.UserRole)
                if jid == want:
                    lw.setCurrentItem(it)
                if len(multi) > 1 and not follow and jid in multi:
                    it.setSelected(True)
            lw.verticalScrollBar().setValue(scroll)
        lw.blockSignals(False)
        lw.viewport().update()
        n = len(self.jobs)
        self.gallery_count.setText(f"{len(jobs)} de {n}" if len(jobs) != n else f"{n}")
        lw.setVisible(bool(jobs))
        self.gallery_empty.setVisible(not jobs)

    def _page(self, content: QWidget, kicker: str, title: str, sub: str) -> QScrollArea:
        """Pestaña con cabecera (etiqueta, título y descripción) y desplazamiento."""
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(8, 10, 12, 10)
        lay.setSpacing(2)
        k = QLabel(kicker)
        k.setObjectName("kicker")
        t = QLabel(title)
        t.setObjectName("paneTitle")
        d = QLabel(sub)
        d.setObjectName("paneSub")
        d.setWordWrap(True)
        for lb in (k, t, d):
            lb.setWordWrap(True)
            lay.addWidget(lb)
        # Que nada obligue a ensanchar el panel: los combos con textos largos se recortan y muestran
        # el texto completo al abrirlos.
        for cb in content.findChildren(QComboBox):
            cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(8)
            cb.view().setMinimumWidth(cb.view().sizeHintForColumn(0) + 30)
        for sb in content.findChildren(QAbstractSpinBox):
            sb.setMinimumWidth(70)
        for fl in [content.layout(), *[w.layout() for w in content.findChildren(QWidget)]]:
            if isinstance(fl, QFormLayout):   # en paneles estrechos el campo baja debajo de su etiqueta
                fl.setRowWrapPolicy(QFormLayout.WrapLongRows)
        for lb in content.findChildren(QLabel):
            if not lb.wordWrap() and lb.minimumSizeHint().width() > 150:
                lb.setWordWrap(True)
        for btn in content.findChildren(QPushButton):   # botones con texto largo: se ajustan al panel
            if btn.sizeHint().width() > 260:
                btn.setMinimumWidth(120)
        lay.addSpacing(12)
        form = content.layout()
        if isinstance(form, QFormLayout):
            form.setContentsMargins(0, 0, 0, 0)
            form.setVerticalSpacing(11)
            form.setHorizontalSpacing(12)
            form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        lay.addWidget(content)
        lay.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setFrameShape(QScrollArea.NoFrame)
        area.setWidget(inner)
        return area

    def _apply_tips(self):
        """Ayuda emergente en cada control (y en su etiqueta del formulario)."""
        buttons = {b.text(): b for b in self.findChildren(QPushButton)}
        for key, (title, what, when, tip) in TIPS.items():
            if key.startswith("btn:"):
                w = buttons.get(key[4:])
            elif key in ("act_open", "act_claude"):
                w = getattr(self, f"{key}_widget", None)
            else:
                w = getattr(self, key, None)
                if w is None:
                    w = getattr(self.vt_page, key, None)
            if not isinstance(w, QWidget):
                continue
            set_tip(w, title, what, when, tip)
            lay = w.parentWidget().layout() if w.parentWidget() else None
            if isinstance(lay, QFormLayout):
                label = lay.labelForField(w)
                if label is not None:
                    set_tip(label, title, what, when, tip)
        for b in self.findChildren(QPushButton, "primary"):
            self.glows.append(GlowFilter(b, palette(self.theme_name)["accent3"]))

    def _engine_combo(self, options: list[tuple[str, str]]) -> QComboBox:
        cb = QComboBox()
        for label, value in options:
            cb.addItem(label, value)
        # Que el texto largo no ensanche el panel: se recorta y la lista desplegable lo muestra entero.
        cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(12)
        cb.view().setMinimumWidth(cb.view().sizeHintForColumn(0) + 30)
        return cb

    def _tab_image(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.img_pick = FilePicker("Imagen de referencia", IMAGE_FILTER, preview=True)
        f.addRow(self.img_pick)
        # Vistas extra opcionales: con ellas la forma (y la textura en CPU) sale mucho más fiel.
        self.img_views = QCheckBox("Más vistas del mismo objeto (opcional)")
        f.addRow(self.img_views)
        self.img_views_panel = QFrame()
        self.img_views_panel.setObjectName("subPanel")
        vl = QVBoxLayout(self.img_views_panel)
        vl.setContentsMargins(10, 10, 10, 10)
        self.img_left = FilePicker("Izquierda", IMAGE_FILTER, preview=True, preview_h=90, compact=True)
        self.img_back = FilePicker("Atrás", IMAGE_FILTER, preview=True, preview_h=90, compact=True)
        self.img_right = FilePicker("Derecha", IMAGE_FILTER, preview=True, preview_h=90, compact=True)
        self._views_body = [self.img_left, self.img_back, self.img_right]
        vl.addWidget(ResponsiveRow(self._views_body, min_width=135))
        hint = QLabel("Misma pose y distancia. «Izquierda» es el lado izquierdo del objeto, no el tuyo.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        vl.addWidget(hint)
        self.img_views_panel.setVisible(False)
        self.img_views.toggled.connect(self.img_views_panel.setVisible)
        f.addRow(self.img_views_panel)
        self.img_engine = self._engine_combo([
            ("Automático (Hunyuan3D 2.1)", "auto"),
            ("Hunyuan3D 2.1 — calidad", "hunyuan21"),
            ("Hunyuan3D 2 mini — rápido", "hunyuan2mini"),
            ("Hunyuan3D 2mv — varias vistas", "hunyuan2mv"),
            ("Stable Fast 3D — vista previa", "sf3d"),
            ("TripoSR en CPU — sin GPU, lento", "triposr"),
            ("Simulado (sin GPU)", "mock"),
        ])
        f.addRow("Motor", self.img_engine)
        self.img_texture = QCheckBox("Generar textura PBR")
        self.img_texture.setChecked(True)
        f.addRow(self.img_texture)
        self.img_steps = QSpinBox()
        self.img_steps.setRange(5, 100)
        self.img_steps.setValue(30)
        f.addRow("Pasos", self.img_steps)
        self.img_octree = self._engine_combo([("256 (recomendado 12 GB)", "256"), ("384", "384"), ("192 (rápido)", "192")])
        f.addRow("Resolución", self.img_octree)
        self.img_seed = QSpinBox()
        self.img_seed.setRange(0, 2**31 - 1)
        self.img_seed.setValue(1234)
        f.addRow("Semilla", self.img_seed)
        self.img_variants = QSpinBox()
        self.img_variants.setRange(1, 8)
        self.img_variants.setValue(1)
        self.img_variants.setSuffix(" resultado(s)")
        f.addRow("Variaciones", self.img_variants)
        b = QPushButton("Generar modelo 3D")
        b.setMinimumHeight(38)
        b.setObjectName("primary")
        b.clicked.connect(self.run_image)
        f.addRow(b)
        bb = QPushButton("Lote: carpeta de imágenes…")
        bb.clicked.connect(self.run_image_batch)
        f.addRow(bb)
        return w

    def _tab_text(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.txt_prompt = QPlainTextEdit()
        self.txt_prompt.setPlaceholderText("Ej: cofre de madera medieval con herrajes dorados")
        self.txt_prompt.setMaximumHeight(120)
        f.addRow(QLabel("Descripción"))
        f.addRow(self.txt_prompt)
        self.txt_engine = self._engine_combo([("Automático (SDXL-Turbo → Hunyuan3D)", "auto"),
                                              ("En CPU (SD-Turbo → TripoSR, sin GPU)", "triposr"),
                                              ("Simulado (sin GPU)", "mock")])
        f.addRow("Motor", self.txt_engine)
        self.txt_shape = self._engine_combo([("Hunyuan3D 2.1", "hunyuan21"), ("Hunyuan3D 2 mini", "hunyuan2mini"),
                                             ("Stable Fast 3D", "sf3d")])
        f.addRow("Motor 3D", self.txt_shape)
        self.txt_tpose = QCheckBox("Pose en T (personajes listos para riggear)")
        self.txt_tpose.setChecked(self.settings.value("txt_tpose", "false") == "true")
        self.txt_tpose.toggled.connect(lambda v: self.settings.setValue("txt_tpose", "true" if v else "false"))
        f.addRow(self.txt_tpose)
        self.txt_texture = QCheckBox("Generar textura PBR")
        self.txt_texture.setChecked(True)
        f.addRow(self.txt_texture)
        self.txt_seed = QSpinBox()
        self.txt_seed.setRange(0, 2**31 - 1)
        self.txt_seed.setValue(1234)
        f.addRow("Semilla", self.txt_seed)
        b = QPushButton("Generar desde texto")
        b.setMinimumHeight(38)
        b.setObjectName("primary")
        b.clicked.connect(self.run_text)
        f.addRow(b)
        return w

    def _tab_texture(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        f.addRow(QLabel("Usa el modelo actual y una imagen de referencia, o describe la textura con texto."))
        self.tex_pick = FilePicker("Imagen de referencia", IMAGE_FILTER, preview=True)
        f.addRow(self.tex_pick)
        self.tex_prompt = QLineEdit()
        self.tex_prompt.setPlaceholderText("Ej: armadura medieval oxidada · estilo caricatura · piel de dragón verde")
        f.addRow("O con texto", self.tex_prompt)
        self.tex_engine = self._engine_combo([("Hunyuan3D paint", "auto"), ("Simulado (sin GPU)", "mock")])
        f.addRow("Motor", self.tex_engine)
        b = QPushButton("Texturizar modelo actual")
        b.setMinimumHeight(38)
        b.setObjectName("primary")
        b.clicked.connect(self.run_texture)
        f.addRow(b)

        box = QGroupBox("Mejorar textura (4K / 8K)")
        bf = QFormLayout(box)
        self.up_res = self._engine_combo([("8K (8192 px)", "8192"), ("4K (4096 px)", "4096"),
                                          ("2K (2048 px)", "2048")])
        bf.addRow("Resolución", self.up_res)
        self.up_normal = QCheckBox("Normal map")
        self.up_normal.setChecked(True)
        self.up_rough = QCheckBox("Rugosidad + metálico (ORM)")
        self.up_rough.setChecked(True)
        row = QHBoxLayout()
        row.addWidget(self.up_normal)
        row.addWidget(self.up_rough)
        bf.addRow(row)
        self.up_strength = QDoubleSpinBox()
        self.up_strength.setRange(0.2, 10.0)
        self.up_strength.setSingleStep(0.5)
        self.up_strength.setValue(2.0)
        bf.addRow("Relieve del normal", self.up_strength)
        self.up_metal = QDoubleSpinBox()
        self.up_metal.setRange(0.0, 1.0)
        self.up_metal.setSingleStep(0.1)
        bf.addRow("Metálico", self.up_metal)
        hint = QLabel("Escala con Real-ESRGAN en la GPU (sin GPU usa Lanczos). Los mapas PNG "
                      "salen junto al modelo al exportar.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        bf.addRow(hint)
        b2 = QPushButton("Mejorar textura del modelo actual")
        b2.setMinimumHeight(38)
        b2.setObjectName("primary")
        b2.clicked.connect(self.run_texture_upscale)
        bf.addRow(b2)
        f.addRow(box)
        return w

    def run_texture_upscale(self):
        src = self._source_params()
        if src is None:
            return
        params, files = src
        params.update(resolution=int(self.up_res.currentData()), normal=self.up_normal.isChecked(),
                      roughness=self.up_rough.isChecked(), normal_strength=self.up_strength.value(),
                      metallic=self.up_metal.value())
        self._submit("texture_upscale", params, files)

    def _tab_remesh(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.rm_mode = self._engine_combo([("Reducir triángulos (conserva textura)", "decimate"),
                                           ("Retopología a quads (Blender QuadriFlow)", "quad")])
        f.addRow("Modo", self.rm_mode)
        self.rm_faces = QSpinBox()
        self.rm_faces.setRange(100, 2_000_000)
        self.rm_faces.setSingleStep(1000)
        self.rm_faces.setValue(10000)
        f.addRow("Caras objetivo", self.rm_faces)
        self.rm_sym = QCheckBox("Simetría en X (sólo quads)")
        f.addRow(self.rm_sym)
        presets = QHBoxLayout()
        for label, n in (("Móvil 2k", 2000), ("Juego 10k", 10000), ("Héroe 30k", 30000)):
            pb = QPushButton(label)
            pb.clicked.connect(lambda _=False, n=n: self.rm_faces.setValue(n))
            presets.addWidget(pb)
        f.addRow(presets)
        note = QLabel("La retopología a quads pierde la textura; vuelve a texturizar después.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        f.addRow(note)
        b = QPushButton("Aplicar remesh al modelo actual")
        b.setMinimumHeight(38)
        b.setObjectName("primary")
        b.clicked.connect(self.run_remesh)
        f.addRow(b)

        box = QGroupBox("Subir a high poly")
        hf = QFormLayout(box)
        hf.setVerticalSpacing(10)
        self.hp_mode = self._engine_combo([("Subdividir y detallar (sin GPU)", "detail"),
                                           ("Regenerar con IA (GPU, más detalle real)", "ai")])
        hf.addRow("Método", self.hp_mode)
        self.hp_target = self._engine_combo([("×16 caras", "x16"), ("×4 caras", "x4"), ("200 mil", "200k"),
                                             ("500 mil", "500k"), ("1 millón", "1m")])
        hf.addRow("Densidad", self.hp_target)
        self.hp_smooth = QDoubleSpinBox()
        self.hp_smooth.setRange(0.0, 1.0)
        self.hp_smooth.setSingleStep(0.1)
        self.hp_smooth.setValue(0.3)
        hf.addRow("Suavizado", self.hp_smooth)
        self.hp_detail = QDoubleSpinBox()
        self.hp_detail.setRange(0.0, 5.0)
        self.hp_detail.setSingleStep(0.25)
        self.hp_detail.setValue(1.0)
        hf.addRow("Relieve de textura", self.hp_detail)
        self.hp_octree = self._engine_combo([("384 (recomendado 12 GB)", "384"), ("512 (máximo, experimental)", "512")])
        hf.addRow("Resolución IA", self.hp_octree)
        self.hp_bake = QCheckBox("Hornear normal y desplazamiento al low poly")
        self.hp_bake.setChecked(True)
        hf.addRow(self.hp_bake)
        self.hp_bake_res = self._engine_combo([("2K (2048)", "2048"), ("4K (4096)", "4096"), ("1K (1024)", "1024")])
        hf.addRow("Tamaño del horneado", self.hp_bake_res)

        def sync():
            ai = self.hp_mode.currentData() == "ai"
            for wdg in (self.hp_smooth, self.hp_detail, self.hp_target):
                wdg.setEnabled(not ai)
            self.hp_octree.setEnabled(ai)
            self.hp_bake_res.setEnabled(self.hp_bake.isChecked())
        self.hp_mode.currentIndexChanged.connect(sync)
        self.hp_bake.toggled.connect(sync)
        sync()
        b2 = QPushButton("Subir a high poly")
        b2.setMinimumHeight(38)
        b2.setObjectName("primary")
        b2.clicked.connect(self.run_upres)
        hf.addRow(b2)
        f.addRow(box)
        return w

    def run_upres(self):
        src = self._source_params()
        if src is None:
            return
        params, files = src
        params.update(mode=self.hp_mode.currentData(), target_faces=self.hp_target.currentData(),
                      smooth=self.hp_smooth.value(), detail=self.hp_detail.value(),
                      octree_resolution=int(self.hp_octree.currentData()), bake=self.hp_bake.isChecked(),
                      bake_resolution=int(self.hp_bake_res.currentData()))
        self._submit("upres", params, files)

    ANIMS = [("idle", "Idle"), ("walk", "Caminar"), ("run", "Correr"), ("jump", "Saltar"),
             ("climb", "Trepar"), ("swim", "Nadar"), ("fly", "Volar"), ("crawl", "Reptar"),
             ("flex", "Prueba de pesos")]
    # Tipos de esqueleto y los clips que tiene cada uno (el servidor ignora los demás).
    SPECIES = [
        ("auto", "Automático (detecta la criatura)", None,
         "Mira la forma del modelo, cuenta los pies y elige el esqueleto: humanoide, cuadrúpedo, ave, serpiente, "
         "pez, araña, insecto o dragón."),
        ("humanoid", "Humanoide (huesos del maniquí UE5)", "idle walk run jump climb swim flex",
         "Nombres del maniquí de UE5 (pelvis, spine_01, upperarm_l…): retarget directo en Unreal. Pose T o A, de frente."),
        ("quadruped", "Cuadrúpedo (perro, caballo, gato…)", "idle walk run jump flex",
         "Columna, cuello, cabeza, cola y cuatro patas de tres huesos colocadas donde están los pies."),
        ("bird", "Ave (patas y alas)", "idle walk run fly flex",
         "Dos patas, cuello, cola y alas (abiertas o plegadas)."),
        ("snake", "Serpiente / gusano", "idle crawl swim flex",
         "Cadena de 20 huesos de la cola a la cabeza para ondular."),
        ("fish", "Pez", "idle swim flex", "Cadena de 7 huesos; la cola mueve más que la cabeza."),
        ("spider", "Araña (8 patas)", "idle walk run flex", "Abdomen, tórax, cabeza y 8 patas de dos segmentos."),
        ("insect", "Insecto (6 patas)", "idle walk run flex", "Cuerpo y 6 patas con paso en trípode."),
        ("dragon", "Dragón / criatura con alas", "idle walk run jump fly flex",
         "Cuadrúpedo con alas en la espalda."),
        ("generic", "Cadena genérica (tentáculo, cola…)", "idle crawl swim flex",
         "Una cadena de huesos a lo largo del objeto."),
        ("unirig", "IA con UniRig (cualquier forma, GPU)", "flex",
         "La IA predice huesos y pesos para cualquier forma. Necesita GPU NVIDIA y el componente UniRig."),
    ]

    def _tab_game(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.gr_name = QLineEdit("Modelo")
        f.addRow("Nombre", self.gr_name)
        self.gr_clean = QCheckBox("Limpiar y rellenar huecos")
        self.gr_clean.setChecked(True)
        f.addRow(self.gr_clean)
        self.gr_sym = self._engine_combo([("Sin simetría", ""), ("Copiar lado +X sobre −X", "+x"),
                                          ("Copiar lado −X sobre +X", "-x")])
        f.addRow("Simetría", self.gr_sym)
        self.gr_open = QCheckBox("Abrir y vaciar por arriba (botes, tazas, macetas)")
        f.addRow(self.gr_open)
        self.gr_open_h = QSpinBox()
        self.gr_open_h.setRange(49, 99)
        self.gr_open_h.setValue(49)
        self.gr_open_h.setSpecialValueText("Automático (sigue la tapa)")
        self.gr_open_h.setSuffix(" % de la altura")
        f.addRow("Cortar a", self.gr_open_h)
        self.gr_wall = QDoubleSpinBox()
        self.gr_wall.setRange(0.2, 15.0)
        self.gr_wall.setSingleStep(0.5)
        self.gr_wall.setValue(2.0)
        self.gr_wall.setSuffix(" % del tamaño")
        f.addRow("Grosor de pared", self.gr_wall)
        self.gr_open.toggled.connect(lambda on: (self.gr_open_h.setEnabled(on), self.gr_wall.setEnabled(on)))
        self.gr_open_h.setEnabled(False)
        self.gr_wall.setEnabled(False)
        self.gr_height = QDoubleSpinBox()
        self.gr_height.setRange(0.0, 500.0)
        self.gr_height.setDecimals(2)
        self.gr_height.setSingleStep(0.1)
        self.gr_height.setSpecialValueText("Sin cambiar")
        self.gr_height.setSuffix(" m")
        f.addRow("Alto real", self.gr_height)
        self.gr_lods = self._engine_combo([("3 LODs (50 %, 25 %, 12 %)", "3"), ("2 LODs", "2"), ("1 LOD", "1"),
                                           ("Sin LODs", "0")])
        f.addRow("LODs", self.gr_lods)
        b = QPushButton("Dejar listo para el juego")
        b.setMinimumHeight(38)
        b.setObjectName("primary")
        b.clicked.connect(self.run_gameready)
        f.addRow(b)

        box = QGroupBox("Low poly con texturas PBR horneadas")
        bf = QFormLayout(box)
        bf.setVerticalSpacing(10)
        self.bk_faces = QSpinBox()
        self.bk_faces.setRange(500, 500_000)
        self.bk_faces.setSingleStep(1000)
        self.bk_faces.setValue(10000)
        bf.addRow("Triángulos", self.bk_faces)
        self.bk_quads = QCheckBox("Rehacer en quads (QuadriFlow) en vez de reducir")
        bf.addRow(self.bk_quads)
        self.bk_res = self._engine_combo([("2K (2048)", "2048"), ("4K (4096)", "4096"), ("1K (1024)", "1024")])
        bf.addRow("Tamaño", self.bk_res)
        maps = QGridLayout()
        self.bk_maps = {}
        for i, (k, label) in enumerate((("basecolor", "Color"), ("normal", "Normal"), ("ao", "AO"),
                                        ("roughness", "Rugosidad"), ("metallic", "Metálico"))):
            cb = QCheckBox(label)
            cb.setChecked(True)
            self.bk_maps[k] = cb
            maps.addWidget(cb, i // 3, i % 3)
        bf.addRow(maps)
        bb = QPushButton("Hornear low poly")
        bb.setMinimumHeight(36)
        bb.clicked.connect(self.run_bake)
        bf.addRow(bb)
        f.addRow(box)

        ubox = QGroupBox("Smart UV (desplegar UV limpias)")
        uf = QFormLayout(ubox)
        uf.setVerticalSpacing(10)
        self.uv_res = self._engine_combo([("2K (2048)", "2048"), ("4K (4096)", "4096"), ("1K (1024)", "1024")])
        uf.addRow("Textura", self.uv_res)
        ub = QPushButton("Rehacer UV del modelo actual")
        ub.setMinimumHeight(36)
        ub.clicked.connect(self.run_uv)
        uf.addRow(ub)
        f.addRow(ubox)

        pbox = QGroupBox("Separar en partes")
        pf = QFormLayout(pbox)
        pf.setVerticalSpacing(10)
        self.pt_mode = self._engine_combo([("Personaje: cabeza, pelo, brazos, manos, piernas…", "character"),
                                           ("Objeto: cortar por los pliegues", "shape")])
        pf.addRow("Tipo", self.pt_mode)
        self.pt_count = QSpinBox()
        self.pt_count.setRange(0, 10)
        self.pt_count.setSpecialValueText("Automático")
        pf.addRow("Partes", self.pt_count)
        self.pt_remove = QLineEdit()
        pf.addRow("Quitar partes", self.pt_remove)
        self.pt_cap = QCheckBox("Tapar los cortes (cada pieza cerrada)")
        self.pt_cap.setChecked(True)
        pf.addRow(self.pt_cap)
        self.pt_complete = QCheckBox("Completar lo oculto de cada pieza (IA con GPU)")
        pf.addRow(self.pt_complete)

        def mode_changed():
            char = self.pt_mode.currentData() == "character"
            pf.setRowVisible(self.pt_count, not char)
            self.pt_cap.setVisible(char)
            self.pt_cap.setEnabled(not self.pt_complete.isChecked())
            self.pt_remove.setPlaceholderText("Ej: casco, mochila, otros  (vacío = nada)" if char
                                              else "Ej: 2  (vacío = no quitar nada)")
        self.pt_mode.currentIndexChanged.connect(mode_changed)
        self.pt_complete.toggled.connect(mode_changed)
        mode_changed()
        pb = QPushButton("Separar partes")
        pb.setMinimumHeight(36)
        pb.clicked.connect(self.run_parts)
        pf.addRow(pb)
        f.addRow(pbox)
        return w

    def _tab_print(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.pr_name = QLineEdit("modelo")
        f.addRow("Nombre", self.pr_name)
        self.pr_height = QDoubleSpinBox()
        self.pr_height.setRange(1.0, 2000.0)
        self.pr_height.setDecimals(1)
        self.pr_height.setSingleStep(10.0)
        self.pr_height.setValue(float(self.settings.value("pr_height", 100.0)))
        self.pr_height.setSuffix(" mm")
        f.addRow("Alto final", self.pr_height)
        self.pr_wall = QDoubleSpinBox()
        self.pr_wall.setRange(0.1, 10.0)
        self.pr_wall.setDecimals(2)
        self.pr_wall.setSingleStep(0.1)
        self.pr_wall.setValue(float(self.settings.value("pr_wall", 0.8)))
        self.pr_wall.setSuffix(" mm")
        f.addRow("Pared mínima", self.pr_wall)
        self.pr_repair = QCheckBox("Reparar: tapar huecos y orientar caras")
        self.pr_repair.setChecked(True)
        f.addRow(self.pr_repair)
        box = QGroupBox("Formatos")
        bl = QHBoxLayout(box)
        self.pr_stl = QCheckBox("STL")
        self.pr_3mf = QCheckBox("3MF")
        self.pr_stl.setChecked(True)
        self.pr_3mf.setChecked(True)
        bl.addWidget(self.pr_stl)
        bl.addWidget(self.pr_3mf)
        f.addRow(box)
        c = QPushButton("Comprobar imprimibilidad")
        c.setMinimumHeight(36)
        c.clicked.connect(lambda: self.run_print(check_only=True))
        f.addRow(c)
        b = QPushButton("Exportar para imprimir")
        b.setMinimumHeight(38)
        b.setObjectName("primary")
        b.clicked.connect(lambda: self.run_print(check_only=False))
        f.addRow(b)
        hint = QLabel("Se guarda en la carpeta de Exportar, con Z hacia arriba y apoyado en la cama. "
                      "Pared mínima ≈ el diámetro de tu boquilla (0.4 mm → 0.8 mm de pared).")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        f.addRow(hint)
        return w

    def _tab_rig(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        f.setVerticalSpacing(10)
        self.rig_species = self._engine_combo([(label, key) for key, label, _c, _d in self.SPECIES])
        f.addRow("Esqueleto", self.rig_species)
        info = QLabel()
        info.setWordWrap(True)
        info.setObjectName("muted")
        f.addRow(info)
        self.rig_flip = QCheckBox("Invertir cabeza y cola")
        f.addRow(self.rig_flip)
        self.rig_target = self._engine_combo([("Unreal Engine 5", "ue5"), ("Blender / Unity", "blender")])
        f.addRow("Destino FBX", self.rig_target)

        box = QGroupBox("Animaciones de prueba")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(14)
        saved = str(self.settings.value("rig_anims", "idle,walk")).split(",")
        self.rig_anims: dict[str, QCheckBox] = {}
        for i, (key, label) in enumerate(self.ANIMS):
            cb = QCheckBox(label)
            cb.setChecked(key in saved)
            cb.toggled.connect(self._save_rig_anims)
            setattr(self, f"an_{key}", cb)
            self.rig_anims[key] = cb
            grid.addWidget(cb, i // 2, i % 2)
        anote = QLabel("Clips en el sitio y en bucle para revisar pesos en el visor. Cada criatura usa sólo los "
                       "suyos. Las animaciones finales del juego se hacen mejor en Unreal o en Blender.")
        anote.setWordWrap(True)
        anote.setObjectName("muted")
        grid.addWidget(anote, 5, 0, 1, 2)
        f.addRow(box)

        def sync():
            key = self.rig_species.currentData()
            entry = next(e for e in self.SPECIES if e[0] == key)
            info.setText(entry[3])
            allowed = set(entry[2].split()) if entry[2] else None
            for k, cb in self.rig_anims.items():
                cb.setEnabled(allowed is None or k in allowed)
            self.rig_flip.setEnabled(key not in ("humanoid", "unirig"))
        self.rig_species.setCurrentIndex(max(0, self.rig_species.findData(self.settings.value("rig_species", "auto"))))
        self.rig_species.currentIndexChanged.connect(sync)
        self.rig_species.currentIndexChanged.connect(
            lambda: self.settings.setValue("rig_species", self.rig_species.currentData()))
        sync()
        b = QPushButton("Riggear modelo actual")
        b.setMinimumHeight(38)
        b.setObjectName("primary")
        b.clicked.connect(self.run_rig)
        f.addRow(b)

        mbox = QGroupBox("Animación desde video")
        mf = QFormLayout(mbox)
        mnote = QLabel("Graba a una persona de cuerpo entero (de frente, sin cortar pies ni manos) y el personaje "
                       "copia el movimiento. Necesita un modelo ya riggeado como humanoide.")
        mnote.setWordWrap(True)
        mnote.setObjectName("muted")
        mf.addRow(mnote)
        self.mc_video = FilePicker("Video con la persona moviéndose", VIDEO_FILTER)
        mf.addRow(self.mc_video)
        self.mc_name = QLineEdit(str(self.settings.value("mc_name", "Video")))
        mf.addRow("Nombre del clip", self.mc_name)
        self.mc_seconds = QSpinBox()
        self.mc_seconds.setRange(1, 120)
        self.mc_seconds.setSuffix(" s")
        self.mc_seconds.setValue(int(self.settings.value("mc_seconds", 15)))
        mf.addRow("Duración máxima", self.mc_seconds)
        self.mc_mirror = QCheckBox("Espejo (video de webcam o selfie)")
        self.mc_mirror.setChecked(str(self.settings.value("mc_mirror", "false")) == "true")
        mf.addRow(self.mc_mirror)
        self.mc_root = QCheckBox("Mover todo el cuerpo (saltos, agacharse, pasos)")
        self.mc_root.setChecked(str(self.settings.value("mc_root", "true")) == "true")
        mf.addRow(self.mc_root)
        mb = QPushButton("Animar desde video")
        mb.setMinimumHeight(38)
        mb.clicked.connect(self.run_mocap)
        mf.addRow(mb)
        f.addRow(mbox)

        vmove = QLabel("¿Buscas el avatar VTuber (.vrm)? Ahora tiene su propio apartado: botón «VTuber» "
                       "arriba, con VTuber 2D, avatar 3D y en vivo con cámara y micrófono.")
        vmove.setWordWrap(True)
        vmove.setObjectName("muted")
        f.addRow(vmove)
        return w

    def run_mocap(self):
        src = self._source_params()
        if src is None:
            return
        video = self.mc_video.path()
        if not video:
            QMessageBox.information(self, APP_NAME, "Elige el video con la persona moviéndose.")
            return
        name = self.mc_name.text().strip() or "Video"
        s = self.settings
        s.setValue("mc_name", name)
        s.setValue("mc_seconds", self.mc_seconds.value())
        s.setValue("mc_mirror", "true" if self.mc_mirror.isChecked() else "false")
        s.setValue("mc_root", "true" if self.mc_root.isChecked() else "false")
        params, files = src
        params.update(name=name, max_seconds=self.mc_seconds.value(), mirror=self.mc_mirror.isChecked(),
                      move_root=self.mc_root.isChecked(), target=self.rig_target.currentData())
        self._submit("mocap", params, files + [video])

    def run_vtuber(self):
        src = self._source_params()
        if src is None:
            return
        title = self.vt_title.text().strip() or "Avatar"
        s = self.settings
        s.setValue("vt_title", title)
        s.setValue("vt_author", self.vt_author.text().strip())
        s.setValue("vt_height", self.vt_height.value())
        s.setValue("vt_commercial", "true" if self.vt_commercial.isChecked() else "false")
        start = Path(str(s.value("vt_dir", Path.home() / "Documents"))) / f"{title}.vrm"
        dest, _ = QFileDialog.getSaveFileName(self, "Guardar avatar VRM", str(start), "Avatar VRM (*.vrm)")
        if not dest:
            return
        s.setValue("vt_dir", str(Path(dest).parent))
        params, files = src
        params.update(title=title, author=self.vt_author.text().strip(), height=self.vt_height.value(),
                      hair_chains=self.vt_hair.value(), commercial=self.vt_commercial.isChecked())
        job = self._submit("vtuber", params, files)
        if job:
            self.pending_vrm[job["id"]] = Path(dest)

    def _save_rig_anims(self, *_):
        self.settings.setValue("rig_anims", ",".join(k for k, cb in self.rig_anims.items() if cb.isChecked()))

    def _tab_export(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.ex_name = QLineEdit("modelo")
        f.addRow("Nombre", self.ex_name)
        self.ex_target = self._engine_combo([("Unreal Engine 5", "ue5"), ("Blender / Unity", "blender")])
        f.addRow("Destino", self.ex_target)
        box = QGroupBox("Formatos")
        bl = QHBoxLayout(box)
        self.ex_glb = QCheckBox("GLB")
        self.ex_obj = QCheckBox("OBJ")
        self.ex_fbx = QCheckBox("FBX")
        for cb in (self.ex_glb, self.ex_obj, self.ex_fbx):
            cb.setChecked(True)
            bl.addWidget(cb)
        f.addRow(box)

        # Exportación directa: .blend listo para abrir y paquete que se importa solo en UE5.
        direct = QGroupBox("Directo a Blender / Unreal")
        dl = QVBoxLayout(direct)
        self.ex_blend = QCheckBox("Archivo .blend (material PBR y texturas dentro)")
        self.ex_open_blend = QCheckBox("Abrir en Blender al terminar")
        self.ex_ue5 = QCheckBox("Paquete UE5 (malla + texturas + script de importación)")
        self.ex_blend.setChecked(self.settings.value("ex_blend", "false") == "true")
        self.ex_open_blend.setChecked(self.settings.value("ex_open_blend", "true") == "true")
        self.ex_ue5.setChecked(self.settings.value("ex_ue5", "false") == "true")
        for cb in (self.ex_blend, self.ex_open_blend, self.ex_ue5):
            dl.addWidget(cb)
        self.ex_uproject = QLineEdit(self.settings.value("ex_uproject", ""))
        self.ex_uproject.setPlaceholderText("Proyecto UE5 (.uproject), opcional")
        up = QPushButton("…")
        up.setFixedWidth(42)
        up.clicked.connect(lambda: self.ex_uproject.setText(
            QFileDialog.getOpenFileName(self, "Proyecto de Unreal", self.ex_uproject.text(),
                                        "Proyecto de Unreal (*.uproject)")[0] or self.ex_uproject.text()))
        urow = QHBoxLayout()
        urow.addWidget(self.ex_uproject)
        urow.addWidget(up)
        dl.addLayout(urow)
        hint = QLabel("Con proyecto, el paquete va a <proyecto>/CRONO_Import/<nombre>. En Unreal: "
                      "Tools > Execute Python Script… y elige importar_<nombre>_ue5.py.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        dl.addWidget(hint)
        f.addRow(direct)
        self.ex_dir = QLineEdit(self.settings.value("export_dir", str(Path.home() / "Documents" / "CRONO3D")))
        pick = QPushButton("…")
        pick.setFixedWidth(42)
        pick.clicked.connect(lambda: self.ex_dir.setText(
            QFileDialog.getExistingDirectory(self, "Carpeta de destino", self.ex_dir.text()) or self.ex_dir.text()))
        row = QHBoxLayout()
        row.addWidget(self.ex_dir)
        row.addWidget(pick)
        f.addRow("Carpeta", row)
        b = QPushButton("Exportar modelo actual")
        b.setMinimumHeight(38)
        b.setObjectName("primary")
        b.clicked.connect(self.run_export)
        f.addRow(b)
        return w

    # ------------------------------------------------------------ acciones
    def _submit(self, kind: str, params: dict, files: list[Path] | None = None) -> dict | None:
        deadline = time.time() + 40
        while True:
            try:
                job = self.api.submit(kind, params, files)
                break
            except httpx.ConnectError as exc:
                # El servidor local tarda unos segundos en arrancar: esperar sin congelar la UI.
                if not self._is_local() or time.time() > deadline:
                    QMessageBox.critical(self, APP_NAME, f"No responde el servidor:\n{exc}")
                    return None
                self.statusBar().showMessage("Esperando a que arranque el servidor…")
                for _ in range(5):
                    QApplication.processEvents()
                    time.sleep(0.1)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, APP_NAME, f"No se pudo enviar el trabajo:\n{exc}")
                return None
        self.statusBar().showMessage(f"{KIND_LABEL[kind]} en cola ({job['id']})", 5000)
        self._follow_job = job["id"]
        return job

    def _source_params(self) -> tuple[dict, list[Path]] | None:
        if self.current_local:
            return {}, [self.current_local]
        if self.current_source:
            return {"source": self.current_source}, []
        QMessageBox.information(self, APP_NAME, "Primero genera, selecciona o abre un modelo.")
        return None

    def run_image(self):
        img = self.img_pick.path()
        if not img:
            QMessageBox.information(self, APP_NAME, "Elige una imagen de referencia.")
            return
        params = self._image_params()
        files = [img]
        if self.img_views.isChecked():
            extra = [(k, fp.path()) for k, fp in (("left", self.img_left), ("back", self.img_back),
                                                  ("right", self.img_right)) if fp.path()]
            if extra:
                files += [p for _, p in extra]
                params["view_order"] = ["front"] + [k for k, _ in extra]
        first = None
        for i in range(self.img_variants.value()):
            # GPU: otra semilla; CPU (TripoSR no usa semilla): otro encuadre y umbral.
            job = self._submit("image_to_3d", {**params, "seed": params["seed"] + i, "variation": i}, files)
            if job is None:
                return
            first = first or job["id"]
        if self.img_variants.value() > 1:
            self._follow_job = first
            self.statusBar().showMessage(f"{self.img_variants.value()} variaciones en cola. Al terminar, "
                                         "selecciónalas en el historial (Ctrl + clic) y pulsa Comparar.", 12000)

    def _image_params(self) -> dict:
        return {
            "engine": self.img_engine.currentData(), "texture": self.img_texture.isChecked(),
            "steps": self.img_steps.value(), "octree_resolution": int(self.img_octree.currentData()),
            "seed": self.img_seed.value(),
        }

    def run_image_batch(self):
        folder = QFileDialog.getExistingDirectory(self, "Carpeta con imágenes")
        if not folder:
            return
        imgs = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
        if not imgs:
            QMessageBox.information(self, APP_NAME, "Esa carpeta no tiene imágenes (png, jpg, webp).")
            return
        n = len(imgs) * self.img_variants.value()
        if QMessageBox.question(self, APP_NAME, f"Se pondrán en cola {n} trabajos ({len(imgs)} imágenes"
                                f"{f' × {self.img_variants.value()} variaciones' if n > len(imgs) else ''}). "
                                "Se hacen uno tras otro; puedes dejarlo trabajando. ¿Seguir?") != QMessageBox.Yes:
            return
        params = self._image_params()
        first = None
        for img in imgs:
            for i in range(self.img_variants.value()):
                job = self._submit("image_to_3d", {**params, "seed": params["seed"] + i, "variation": i,
                                                   "batch_name": img.stem}, [img])
                if job is None:
                    return
                first = first or job["id"]
        self._follow_job = first
        self.statusBar().showMessage(f"Lote en cola: {n} trabajos.", 12000)

    def run_text(self):
        prompt = self.txt_prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.information(self, APP_NAME, "Escribe una descripción.")
            return
        self._submit("text_to_3d", {
            "prompt": prompt, "engine": self.txt_engine.currentData(),
            "shape_engine": self.txt_shape.currentData(), "texture": self.txt_texture.isChecked(),
            "seed": self.txt_seed.value(), "t_pose": self.txt_tpose.isChecked(),
        })

    def run_texture(self):
        src = self._source_params()
        img = self.tex_pick.path()
        if src is None:
            return
        prompt = self.tex_prompt.text().strip()
        if not img and not prompt:
            QMessageBox.information(self, APP_NAME, "Elige una imagen de referencia o escribe cómo quieres la textura.")
            return
        params, files = src
        params["engine"] = self.tex_engine.currentData()
        if img:
            files = files + [img]
        else:
            params["prompt"] = prompt
        self._submit("texture", params, files)

    def run_remesh(self):
        src = self._source_params()
        if src is None:
            return
        params, files = src
        params.update(mode=self.rm_mode.currentData(), target_faces=self.rm_faces.value(),
                      symmetry=self.rm_sym.isChecked())
        self._submit("remesh", params, files)

    def run_gameready(self):
        src = self._source_params()
        if src is None:
            return
        params, files = src
        params.update(name=self._asset_name(), clean=self.gr_clean.isChecked(),
                      fill_holes=self.gr_clean.isChecked(), symmetry=self.gr_sym.currentData(),
                      open_height=self.gr_open_h.value() / 100 if self.gr_open.isChecked() and self.gr_open_h.value() > 49 else 0,
                      open_auto=self.gr_open.isChecked() and self.gr_open_h.value() == 49,
                      wall_thickness=self.gr_wall.value() / 100, height_m=self.gr_height.value(),
                      lods=int(self.gr_lods.currentData()))
        self._submit("gameready", params, files)

    def run_bake(self):
        src = self._source_params()
        if src is None:
            return
        params, files = src
        maps = [k for k, cb in self.bk_maps.items() if cb.isChecked()]
        if not maps:
            QMessageBox.information(self, APP_NAME, "Elige al menos un mapa para hornear.")
            return
        params.update(name=self._asset_name(), target_faces=self.bk_faces.value(), quads=self.bk_quads.isChecked(),
                      resolution=int(self.bk_res.currentData()), maps=maps)
        self._submit("bake", params, files)

    def run_uv(self):
        src = self._source_params()
        if src is None:
            return
        params, files = src
        params.update(name=self._asset_name(), resolution=int(self.uv_res.currentData()))
        self._submit("uv", params, files)

    def run_print(self, check_only: bool = False):
        src = self._source_params()
        if src is None:
            return
        params, files = src
        formats = [] if check_only else [n for n, cb in (("stl", self.pr_stl), ("3mf", self.pr_3mf)) if cb.isChecked()]
        if not check_only and not formats:
            QMessageBox.information(self, APP_NAME, "Elige STL, 3MF o los dos.")
            return
        self.settings.setValue("pr_height", self.pr_height.value())
        self.settings.setValue("pr_wall", self.pr_wall.value())
        name = "".join(ch for ch in self.pr_name.text() if ch.isalnum() or ch in "-_") or "modelo"
        params.update(name=name, height_mm=self.pr_height.value(), min_wall_mm=self.pr_wall.value(),
                      repair=self.pr_repair.isChecked(), formats=formats)
        job = self._submit("print3d", params, files)
        if job:
            self.pending_print[job["id"]] = Path(self.ex_dir.text())

    def _show_print_report(self, job: dict, saved: list[Path]):
        r = job.get("params", {}).get("_print")
        if not r:
            return
        sx, sy, sz = r["size_mm"]
        lines = [("✔ Listo para imprimir" if r["printable"] else "✖ Necesita arreglos antes de imprimir"), "",
                 f"Tamaño: {sx:g} × {sy:g} × {sz:g} mm",
                 f"Malla cerrada: {'sí' if r['watertight'] else 'no'} · huecos: {r['holes']:,} · "
                 f"no-manifold: {r['non_manifold']:,} · piezas: {r['bodies']}",
                 f"Paredes de menos de {r['min_wall_mm']:g} mm: {r['thin_fraction'] * 100:.1f} % · "
                 f"voladizos > 45°: {r['overhang_fraction'] * 100:.0f} %"]
        if r.get("volume_cm3"):
            lines.append(f"Volumen: {r['volume_cm3']:g} cm³ (≈ {r['pla_grams']:g} g de PLA si fuera macizo)")
        if r["issues"]:
            lines += ["", "Problemas:"] + [f"• {t}" for t in r["issues"]]
        if r["tips"]:
            lines += ["", "Consejos:"] + [f"• {t}" for t in r["tips"]]
        if saved:
            lines += ["", "Guardado en:"] + [str(p) for p in saved]
        box = QMessageBox.information if r["printable"] else QMessageBox.warning
        box(self, "Impresión 3D", chr(10).join(lines))

    def _on_viewer_event(self, data: dict):
        """Mensajes del visor: «Aplicar al modelo» (Mover) y «Guardar versión» (Editar)."""
        ev = data.get("ev")
        if ev not in ("transform", "edit"):
            return
        src = self._source_params()
        if src is None:
            return
        params, files = src
        if ev == "transform":
            params["matrix"] = [float(x) for x in data.get("matrix") or []]
        else:
            params["edit"] = str(data.get("edit") or "")
        self._submit(ev, params, files)

    def run_parts(self):
        src = self._source_params()
        if src is None:
            return
        params, files = src
        import re
        if self.pt_mode.currentData() == "character":
            remove = [PART_KEYS[k] for k in (_plain(t) for t in re.split(r"[,;]+", self.pt_remove.text()))
                      if k in PART_KEYS]
            params.update(mode="character", remove=remove, cap=self.pt_cap.isChecked())
        else:
            remove = [int(x) for x in re.findall(r"\d+", self.pt_remove.text())]
            params.update(mode="shape", parts=self.pt_count.value(), remove=remove)
        params["complete"] = self.pt_complete.isChecked()
        self._submit("parts", params, files)

    def _asset_name(self) -> str:
        import re
        return re.sub(r"[^A-Za-z0-9_]+", "_", self.gr_name.text().strip()).strip("_") or "Modelo"

    def run_rig(self):
        src = self._source_params()
        if src is None:
            return
        params, files = src
        species = self.rig_species.currentData()
        params.update(target=self.rig_target.currentData(),
                      method="unirig" if species == "unirig" else "template",
                      species=None if species == "unirig" else species, flip=self.rig_flip.isChecked(),
                      animations=[k for k, cb in self.rig_anims.items() if cb.isChecked() and cb.isEnabled()])
        self._submit("rig", params, files)

    def run_export(self):
        src = self._source_params()
        if src is None:
            return
        formats = [n for n, cb in (("glb", self.ex_glb), ("obj", self.ex_obj), ("fbx", self.ex_fbx),
                                   ("blend", self.ex_blend), ("ue5", self.ex_ue5)) if cb.isChecked()]
        if not formats:
            QMessageBox.information(self, APP_NAME, "Elige al menos un formato.")
            return
        name = "".join(ch for ch in self.ex_name.text() if ch.isalnum() or ch in "-_") or "modelo"
        uproject = self.ex_uproject.text().strip()
        if self.ex_ue5.isChecked() and uproject and not Path(uproject).is_file():
            QMessageBox.warning(self, APP_NAME, f"No existe el proyecto:\n{uproject}")
            return
        params, files = src
        params.update(formats=formats, target=self.ex_target.currentData(), name=name)
        s = self.settings
        s.setValue("export_dir", self.ex_dir.text())
        s.setValue("ex_uproject", uproject)
        for key, cb in (("ex_blend", self.ex_blend), ("ex_open_blend", self.ex_open_blend), ("ex_ue5", self.ex_ue5)):
            s.setValue(key, "true" if cb.isChecked() else "false")
        dest = Path(self.ex_dir.text())
        ue_dest = (Path(uproject).parent / "CRONO_Import" / name) if uproject else dest / f"{name}_UE5"
        job = self._submit("export", params, files)
        if job:
            self.pending_downloads[job["id"]] = {
                "dest": dest, "ue_dest": ue_dest,
                "open_blend": self.ex_blend.isChecked() and self.ex_open_blend.isChecked(),
            }

    def open_local_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Abrir modelo", "", MESH_FILTER)
        if not path:
            return
        # Se importa como trabajo: así se ve en el visor y se puede encadenar.
        self._submit("import", {}, [Path(path)])

    # ------------------------------------------------------------- estado
    def _change_server(self):
        url = self.url_edit.text().strip().rstrip("/")
        if url == self.server_url:
            return
        self.server_url = url
        self.settings.setValue("server_url", url)
        self.poller.stop()
        self.poller.wait(2000)
        self.api = Api(url)
        self._ensure_server()
        self.viewer_ready = False
        self._start_poller()

    def _on_health(self, h: dict):
        self.last_health = h
        self._server_down_reported = False
        self.statusBar().clearMessage()
        gpu = h.get("gpu", {})
        if h.get("effective") == "gpu":
            text = f"● {gpu.get('name')} · {gpu.get('vram_gb')} GB"
        elif h.get("effective") == "cpu":
            text = "● IA en CPU (lenta)"
        else:
            text = "● Modo simulado"
        prof = h.get("profile") or {}
        if h.get("effective") == "gpu" and prof.get("id"):
            text += f" · perfil {prof['id']} GB"
        self.blender_path = h.get("blender")
        text += " · Blender ✓" if h.get("blender") else " · sin Blender"
        self.backend_label.setText(text)
        self.req_page.set_health(h)
        self._apply_profile(prof if h.get("effective") == "gpu" else {})
        if not self.viewer_ready:
            self.viewer_ready = True
            self.view.setUrl(QUrl(f"{self.server_url}/viewer/"))

    # ------------------------------------------------------- perfil de GPU
    def _apply_profile(self, prof: dict) -> None:
        """Ofrece las opciones pesadas (forma 512, horneado 8K) sólo si la tarjeta da para ello."""
        key = (prof.get("octree_max", 384), prof.get("octree_default", 256), prof.get("bake_max", 4096))
        if getattr(self, "_profile_key", None) == key:
            return
        self._profile_key = key
        omax, odef, bmax = key
        octree = [("192 (rápido)", "192"), ("256", "256"), ("384 (más detalle)", "384")]
        if omax >= 512:
            octree.append(("512 (máximo, 24 GB)", "512"))
        rec = {256: "256 (recomendado 12 GB)", 384: "384 (recomendado 16-24 GB)"}
        octree = [(rec.get(int(v), lbl) if int(v) == odef else lbl, v) for lbl, v in octree]
        bake = [("1K (1024)", "1024"), ("2K (2048)", "2048"), ("4K (4096)", "4096")]
        if bmax >= 8192:
            bake.append(("8K (8192)", "8192"))
        # Si el usuario no tocó la resolución (sigue en la recomendada), pasa a la nueva recomendada.
        prev = getattr(self, "_octree_default", None)
        untouched = prev is None or self.img_octree.currentData() == prev
        self._refill_combo(self.img_octree, octree, str(odef) if untouched else None)
        self._refill_combo(self.bk_res, bake, None if prev else "2048")
        self._octree_default = str(odef)

    @staticmethod
    def _refill_combo(cb: QComboBox, options: list[tuple[str, str]], select: str | None) -> None:
        keep = select or cb.currentData()
        cb.blockSignals(True)
        cb.clear()
        for label, value in options:
            cb.addItem(label, value)
        idx = cb.findData(keep)
        if idx < 0:  # ya no se ofrece: la mayor que quede
            idx = cb.count() - 1
        cb.setCurrentIndex(idx)
        cb.blockSignals(False)
        cb.view().setMinimumWidth(cb.view().sizeHintForColumn(0) + 30)

    # ------------------------------------------------- carpeta de modelos
    def _relocate_models(self, new: str, move: bool) -> None:
        from app import paths, relocate

        old = paths.MODELS_DIR
        if move:
            # El servidor tiene los modelos abiertos: se apaga antes de moverlos.
            self.poller.stop()
            self.poller.wait(2000)
            self._stop_local_server()
            dlg = QProgressDialog("Moviendo los modelos…", None, 0, 1000, self)
            dlg.setWindowTitle("Carpeta de modelos")
            dlg.setWindowModality(Qt.WindowModal)
            dlg.setMinimumDuration(0)
            dlg.setMinimumWidth(520)
            state = {"done": 0, "total": 1, "name": "", "result": None}

            def work():
                def prog(done, total, name):
                    state.update(done=done, total=total, name=name)
                state["result"] = relocate.move_tree(old, Path(new), prog)

            import threading

            th = threading.Thread(target=work, daemon=True)
            th.start()
            while th.is_alive():
                dlg.setValue(int(1000 * state["done"] / max(1, state["total"])))
                dlg.setLabelText(f"Moviendo a {new}\n{state['name'][-80:]}")
                QApplication.processEvents()
                th.join(0.1)
            dlg.close()
            res = state["result"] or {}
            if res.get("errors"):
                QMessageBox.warning(self, "Carpeta de modelos",
                                    f"Se movieron {res.get('moved', 0)} archivos; {len(res['errors'])} no se pudieron mover "
                                    f"y siguen en {old}:\n\n" + "\n".join(res["errors"][:8]))
        paths.save_setting("models_dir", None if Path(new) == paths.DEFAULT_MODELS_DIR else new)
        self._restart_app()

    def _restart_app(self) -> None:
        """Cierra y vuelve a abrir la app (la carpeta de modelos se lee al arrancar)."""
        env = dict(os.environ)
        if env.pop("CRONO3D_MODELS_AUTO", None):
            env.pop("CRONO3D_MODELS", None)
        cmd = [sys.executable, *sys.argv[1:]] if FROZEN else [sys.executable, str(ROOT / "run_app.py")]
        if not self.close():
            return
        flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
        subprocess.Popen(cmd, cwd=str(ROOT), env=env, creationflags=flags, close_fds=True)
        QApplication.quit()

    def _on_jobs(self, jobs: list):
        selected = self.job_list.currentItem().data(Qt.UserRole) if self.job_list.currentItem() else None
        multi = {it.data(Qt.UserRole) for it in self.job_list.selectedItems()}
        follow = getattr(self, "_follow_job", None)
        prev = self.jobs
        self.jobs = {j["id"]: j for j in jobs}

        # El trabajo recién enviado gana; si no, se respeta lo que eligió el usuario.
        new = follow if follow and follow not in prev else None
        if new and self.gallery_filter not in ("all", "active"):
            self.gallery_filter = "all"
            for b in self.filter_group.buttons():
                b.setChecked(b.text() == "Todo")
        self._fill_gallery(follow=new, selected=selected, multi=multi)
        self._show_detail()

        for jid, j in self.jobs.items():
            old = prev.get(jid, {})
            if j["status"] == "done" and old.get("status") != "done":
                self._on_job_finished(j)
            elif j["status"] == "error" and old.get("status") != "error" and (old or jid == follow):
                self._on_job_failed(j)
        self.vt_page.on_jobs(self.jobs, prev)
        self._update_viewer_busy()

    def _on_job_failed(self, j: dict):
        from app import crash

        detail = j.get("error") or j.get("message") or "Sin detalle"
        first = detail.strip().splitlines()[0] if detail.strip() else "Error"
        crash.show_error(
            f"Falló: {KIND_LABEL.get(j.get('kind'), j.get('kind'))}",
            first, f"Trabajo {j.get('id')} ({j.get('kind')})" + chr(10) + f"Parámetros: {j.get('params')}" + chr(10) * 2 + detail,
            {"Últimas líneas del servidor (server.log)": crash.tail(DATA_DIR / "server.log", 40)},
            kind="trabajo", parent=self)

    def _update_viewer_busy(self):
        """Partículas en el visor mientras hay un trabajo en cola o corriendo."""
        active = [j for j in self.jobs.values() if j["status"] in ("queued", "running")]
        follow = self.jobs.get(getattr(self, "_follow_job", None) or "")
        job = follow if follow in active else (active[0] if active else None)
        if job is None:
            state = {"active": False}
        else:
            label = KIND_LABEL.get(job["kind"], job["kind"])
            state = {"active": True, "title": label,
                     "message": job.get("message") or ("En cola…" if job["status"] == "queued" else "Trabajando…"),
                     "progress": round(float(job.get("progress") or 0), 3),
                     "queued": max(0, len(active) - 1)}
        if state != self._busy_state:
            self._busy_state = state
            self.view.run_js(f"window.setBusy && window.setBusy({json.dumps(state)})")

    def _on_job_finished(self, job: dict):
        if job.get("kind") == "import":
            self.vt_page.check_vrm_import(job)
        if job["id"] in self.pending_downloads:
            info = self.pending_downloads.pop(job["id"])
            dest, ue_dest = info["dest"], info["ue_dest"]
            saved: dict[str, Path] = {}
            for name, rel in job["outputs"].items():
                folder = ue_dest if name.startswith("ue5_") else dest
                try:
                    saved[name] = self.api.download(rel, folder / Path(rel).name)
                except Exception as exc:  # noqa: BLE001
                    self.statusBar().showMessage(f"No se pudo descargar {name}: {exc}", 8000)
            if not saved:
                return
            msg = f"Exportado a {dest}"
            if any(n.startswith("ue5_") for n in saved):
                msg += f" · paquete UE5 en {ue_dest}"
            self.statusBar().showMessage(msg, 12000)
            if info["open_blend"] and "blend" in saved and self._open_in_blender(saved["blend"]):
                return
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(ue_dest if "ue5_script" in saved else dest)))
            return
        if job["id"] in self.pending_print:
            dest = self.pending_print.pop(job["id"])
            saved = []
            for name in ("stl", "3mf"):
                rel = job.get("outputs", {}).get(name)
                if rel:
                    try:
                        saved.append(self.api.download(rel, dest / Path(rel).name))
                    except Exception as exc:  # noqa: BLE001
                        self.statusBar().showMessage(f"No se pudo guardar {name}: {exc}", 8000)
            self._show_print_report(job, saved)
            return
        if job["id"] in self.pending_vrm and "vrm" in job.get("outputs", {}):
            dest = self.pending_vrm.pop(job["id"])
            try:
                self.api.download(job["outputs"]["vrm"], dest)
                self.statusBar().showMessage(f"Avatar guardado en {dest}", 15000)
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(dest.parent)))
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, APP_NAME, f"No se pudo guardar el avatar:" + chr(10) + f"{exc}")
        if job["id"] == getattr(self, "_follow_job", None) and "mesh" in job["outputs"]:
            self._set_current(job)

    def _open_in_blender(self, path: Path) -> bool:
        blender = getattr(self, "blender_path", None)
        if not (blender and self._is_local() and Path(blender).exists()):
            return False
        try:
            subprocess.Popen([blender, str(path)], cwd=str(path.parent))
            return True
        except OSError as exc:
            self.statusBar().showMessage(f"No se pudo abrir Blender: {exc}", 8000)
            return False

    def _on_job_selected(self, cur, _prev=None):
        self._show_detail()
        if cur:
            job = self.jobs.get(cur.data(Qt.UserRole))
            if job and "mesh" in job.get("outputs", {}):
                self._viewer_load(self.api.file_url(job["outputs"]["mesh"]))

    def _show_detail(self):
        it = self.job_list.currentItem()
        job = self.jobs.get(it.data(Qt.UserRole)) if it else None
        if not job:
            self.detail.setPlainText("Haz clic en una tarjeta para verla en el visor. Doble clic la usa como modelo "
                                     "actual. Ctrl + clic en varias para compararlas.")
            self.detail_title.setText("Elige una creación")
            self.progress.setValue(0)
            return
        from app.job_cards import STATUS_TEXT, ago

        self.detail_title.setText(f"{KIND_LABEL.get(job['kind'], job['kind'])} · {STATUS_TEXT.get(job['status'], job['status'])}"
                                  f" · {ago(job['created'])}")
        self.progress.setValue(int(job["progress"] * 100))
        lines = [job["message"] or ""]
        stats = job.get("params", {}).get("_stats", {}).get("mesh")
        if stats:
            lines.append(f"Malla: {stats['faces']:,} caras · {stats['vertices']:,} vértices")
        if job.get("outputs"):
            lines.append("Salidas: " + ", ".join(job["outputs"]))
        if job.get("error"):
            lines.append("\n" + job["error"])
        text = "\n".join(lines)
        if self.detail.toPlainText() != text:
            self.detail.setPlainText(text)

    def _set_current(self, job: dict):
        self.current_source = f"{job['id']}/mesh"
        self.current_local = None
        self.current_label.setText(f"Modelo actual: {KIND_LABEL.get(job['kind'])} ({job['id']})")
        # Partes: el visor las muestra cada una de un color (el modelo sigue con su textura).
        self._viewer_load(self.api.file_url(job["outputs"].get("preview") or job["outputs"]["mesh"]))

    def _use_selected(self):
        it = self.job_list.currentItem()
        job = self.jobs.get(it.data(Qt.UserRole)) if it else None
        if job and "mesh" in job.get("outputs", {}):
            self._set_current(job)

    def _open_job_folder(self):
        it = self.job_list.currentItem()
        if it and self._is_local():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(DATA_DIR / "jobs" / it.data(Qt.UserRole))))

    def _viewer_load(self, url: str):
        self._current_url = url
        if self._comparing:  # un modelo nuevo saca de la comparación
            self._exit_compare()
            return
        self.view.run_js(f"window.loadModel && window.loadModel({json.dumps(url)})")

    def _toggle_compare(self):
        if self._comparing:
            self._exit_compare()
            return
        items = []
        for it in self.job_list.selectedItems():
            j = self.jobs.get(it.data(Qt.UserRole))
            if j and "mesh" in j.get("outputs", {}):
                p = j.get("params", {})
                extra = f" · semilla {p['seed']}" if "seed" in p else ""
                extra += f" · var. {p['variation']}" if p.get("variation") else ""
                items.append({"url": self.api.file_url(j["outputs"]["mesh"]),
                              "label": f"{KIND_LABEL.get(j['kind'], j['kind'])} {time.strftime('%H:%M', time.localtime(j['created']))}{extra}"})
        if len(items) < 2:
            QMessageBox.information(self, APP_NAME, "Selecciona de 2 a 4 trabajos en el historial (Ctrl + clic) "
                                                    "y pulsa Comparar.")
            return
        bg = palette(self.theme_name)["viewer_bg"]
        frag = quote(json.dumps({"items": items[:4], "bg": bg}))
        self._comparing = True
        self.btn_compare.setText("✕ Salir")
        self.view.setUrl(QUrl(f"{self.server_url}/viewer/compare.html#{frag}"))

    def _exit_compare(self):
        self._comparing = False
        self.btn_compare.setText("⇆ Comparar")
        url = f"{self.server_url}/viewer/"
        if self._current_url:
            url += "?model=" + quote(self._current_url, safe="")
        self.view.setUrl(QUrl(url))

    def closeEvent(self, e):
        self.poller.stop()
        self.poller.wait(2000)
        active = [t for t in self.dl.tasks.values() if t.active]
        if active and QMessageBox.question(
                self, APP_NAME, f"Hay {len(active)} descargas en curso. Si cierras se pausan y podrás "
                "reanudarlas después. ¿Cerrar de todos modos?") != QMessageBox.Yes:
            self._start_poller()
            e.ignore()
            return
        for t in active:
            self.dl.pause(t.comp.id) if t.comp.kind != "env" else self.dl.cancel(t.comp.id)
        self.vt_page.shutdown()
        self.view.shutdown()
        self._stop_local_server()
        super().closeEvent(e)


def _plain(text: str) -> str:
    import unicodedata

    t = unicodedata.normalize("NFD", text.strip().lower())
    return " ".join("".join(ch for ch in t if unicodedata.category(ch) != "Mn").split())


# Lo que se puede escribir en «Quitar partes» (modo personaje) -> clave del servidor.
PART_KEYS = {
    **{k: k for k in ("cabeza", "pelo", "casco", "gafas", "torso", "falda", "mochila", "otros",
                      "brazo_izq", "brazo_der", "mano_izq", "mano_der", "pierna_izq", "pierna_der", "pie_izq", "pie_der")},
    "sombrero": "casco", "gorro": "casco", "gorra": "casco", "cabello": "pelo", "bolso": "mochila",
    "armas": "otros", "arma": "otros", "capa": "otros", "lentes": "gafas", "tronco": "torso",
    **{f"{p} {lado}": f"{p}_{s}" for p in ("brazo", "mano", "pierna", "pie")
       for lado, s in (("izquierdo", "izq"), ("izquierda", "izq"), ("izq", "izq"),
                       ("derecho", "der"), ("derecha", "der"), ("der", "der"))},
}


def main():
    os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--ignore-gpu-blocklist")
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    icon = asset("icon.png")
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    from app import crash

    holder: dict = {}

    def context():
        w = holder.get("w")
        h = getattr(w, "last_health", None) or {}
        gpu = h.get("gpu") or {}
        return {"Modo": h.get("effective", "?"), "GPU": gpu.get("name") or gpu.get("reason", "?"),
                "Blender": h.get("blender") or "no", "Servidor": getattr(w, "server_url", "?"),
                "Carpeta": str(ROOT)}

    crash.install(DATA_DIR, context)
    app.aboutToQuit.connect(crash.mark_clean_exit)
    try:
        w = MainWindow()
    except Exception:  # noqa: BLE001  (error al arrancar: ventana bloqueante y salir)
        import traceback

        report = crash.build_report("No se pudo abrir la app", traceback.format_exc())
        path = crash.save_report(report, "arranque")
        crash.CrashDialog("No se pudo abrir la app", "Falló al crear la ventana principal.", report, path).exec()
        crash.mark_clean_exit()
        sys.exit(1)
    holder["w"] = w
    from app.layout import fit_window

    fit_window(w)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

