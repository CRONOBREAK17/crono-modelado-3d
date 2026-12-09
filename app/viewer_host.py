"""Visor 3D en un proceso aparte.

QtWebEngine dibuja WebGL dentro del mismo proceso (no usa un proceso de GPU separado). En
algunas GPU integradas (Intel Iris Xe, sobre todo con pantallas virtuales como Parsec) el
controlador de vídeo falla al cargar un modelo y eso cerraba la app entera. Aquí el visor vive
en su propio proceso, incrustado en la ventana: si se cae, la app sigue abierta y lo reinicia.

Protocolo (una línea JSON por mensaje):
  app -> visor (stdin):  {"op": "url"|"html"|"js"|"bg"|"size"|"quit", "value": ...}
La app pasa el identificador de su ventana (--parent <hwnd>) y el visor se mete dentro de ella.
  visor -> app (stdout): {"ev": "hwnd", "id": int} | {"ev": "loaded", "ok": bool} | {"ev": "page", "data": {...}}
La página habla con la app escribiendo en la consola «@crono {json}» (p. ej. aplicar una transformación).
"""
from __future__ import annotations

import json
import os
import sys
import threading

from PySide6.QtCore import QObject, QProcess, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QWindow  # noqa: F401  (QWindow: lo usa el proceso del visor)
from PySide6.QtWidgets import QLabel, QPushButton, QStackedLayout, QVBoxLayout, QWidget

from app.paths import FROZEN, ROOT

CHROMIUM_FLAGS = "--ignore-gpu-blocklist"


# ------------------------------------------------------------------ proceso del visor
def child_main() -> None:
    os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", CHROMIUM_FLAGS)
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    view = QWebEngineView()
    view.setWindowFlags(Qt.FramelessWindowHint)
    parent_id = int(sys.argv[sys.argv.index("--parent") + 1]) if "--parent" in sys.argv else 0
    out = sys.stdout

    def send(msg: dict) -> None:
        try:
            out.write(json.dumps(msg) + "\n")
            out.flush()
        except (OSError, ValueError, AttributeError):
            os._exit(0)  # la app se cerró

    class Page(QWebEnginePage):
        def javaScriptConsoleMessage(self, level, message, line, source):  # noqa: N802
            if message.startswith("@crono "):
                try:
                    send({"ev": "page", "data": json.loads(message[7:])})
                except ValueError:
                    pass

    view.setPage(Page(view))
    s = view.settings()  # después de setPage: los ajustes son de la página
    s.setAttribute(QWebEngineSettings.WebGLEnabled, True)
    s.setAttribute(QWebEngineSettings.Accelerated2dCanvasEnabled, True)

    class Inbox(QObject):
        msg = Signal(dict)

    inbox = Inbox()

    def handle(m: dict) -> None:
        op, val = m.get("op"), m.get("value")
        if op == "url":
            view.setUrl(QUrl(val))
        elif op == "html":
            view.setHtml(val)
        elif op == "js":
            view.page().runJavaScript(val)
        elif op == "bg":
            view.page().setBackgroundColor(QColor(val))
        elif op == "size":
            view.setGeometry(0, 0, max(1, int(val[0])), max(1, int(val[1])))
        elif op == "quit":
            os._exit(0)  # nada que guardar; así no se queda colgado al soltar la ventana de la app

    inbox.msg.connect(handle, Qt.QueuedConnection)

    def reader() -> None:
        for line in sys.stdin:
            try:
                inbox.msg.emit(json.loads(line))
            except ValueError:
                continue
        inbox.msg.emit({"op": "quit"})  # stdin cerrado: la app ya no está

    threading.Thread(target=reader, daemon=True).start()
    view.loadFinished.connect(lambda ok: send({"ev": "loaded", "ok": bool(ok)}))
    if parent_id:
        # Primero se muestra (QtWebEngine crea aquí su ventana definitiva) y después se mete
        # dentro de la ventana de la app; si se hace antes, la ventana se recrea y queda suelta.
        host = QWindow.fromWinId(parent_id)
        view.move(-32000, -32000)
        view.show()
        app.processEvents()
        view.windowHandle().setParent(host)
        view.setGeometry(0, 0, max(1, host.width()), max(1, host.height()))
    else:
        view.show()
    app.processEvents()
    send({"ev": "hwnd", "id": int(view.winId())})
    app.exec()


# ------------------------------------------------------------------ widget en la app
class RemoteViewer(QWidget):
    """Hace de QWebEngineView para la app, pero el navegador corre en otro proceso."""

    loadFinished = Signal(bool)
    crashed = Signal(int)
    pageEvent = Signal(dict)  # mensajes de la página (console.log("@crono {...}"))

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)
        # Ventana nativa donde el proceso del visor mete la suya.
        self._slot = QWidget()
        self._slot.setAttribute(Qt.WA_NativeWindow)
        self._slot.setAttribute(Qt.WA_DontCreateNativeAncestors)
        self._stack.addWidget(self._slot)

        self._fallen = QWidget()
        fl = QVBoxLayout(self._fallen)
        fl.addStretch(1)
        self._fallen_msg = QLabel()
        self._fallen_msg.setWordWrap(True)
        self._fallen_msg.setAlignment(Qt.AlignCenter)
        self._fallen_msg.setObjectName("paneSub")
        fl.addWidget(self._fallen_msg)
        self._retry = QPushButton("Volver a abrir el visor")
        self._retry.setObjectName("primary")
        self._retry.clicked.connect(self.restart)
        fl.addWidget(self._retry, 0, Qt.AlignCenter)
        fl.addStretch(1)
        self._stack.addWidget(self._fallen)

        self._proc: QProcess | None = None
        self.child_hwnd = 0
        self._buf = b""
        self._queue: list[dict] = []
        self._ready = False
        self._closing = False
        self._last_url: str | None = None
        self._last_html: str | None = None
        self._bg: str | None = None
        self.crash_count = 0
        self._started = False  # se arranca al mostrarse, cuando la ventana nativa ya es definitiva

    def showEvent(self, e):  # noqa: N802
        super().showEvent(e)
        if not self._started:
            self._started = True
            QTimer.singleShot(0, self._start)

    # API parecida a QWebEngineView
    def setUrl(self, url: QUrl) -> None:  # noqa: N802
        self._last_url, self._last_html = url.toString(), None
        self._send({"op": "url", "value": self._last_url})

    def setHtml(self, html: str) -> None:  # noqa: N802
        self._last_html, self._last_url = html, None
        self._send({"op": "html", "value": html})

    def run_js(self, code: str) -> None:
        self._send({"op": "js", "value": code})

    def set_background(self, color: QColor) -> None:
        self._bg = QColor(color).name()
        self._send({"op": "bg", "value": self._bg})

    # proceso
    def _start(self) -> None:
        self._ready = False
        self._buf = b""
        p = QProcess(self)
        args = ["--viewer", "--parent", str(int(self._slot.winId()))]
        p.setProgram(sys.executable)
        p.setArguments(args if FROZEN else [str(ROOT / "run_app.py"), *args])
        p.setWorkingDirectory(str(ROOT))
        p.setProcessChannelMode(QProcess.SeparateChannels)
        p.setStandardErrorFile(QProcess.nullDevice())
        p.readyReadStandardOutput.connect(self._read)
        p.finished.connect(self._finished)
        self._proc = p
        p.start()

    def _send(self, msg: dict) -> None:
        if msg["op"] in ("url", "html"):  # sólo importa la última página pedida
            self._queue = [m for m in self._queue if m["op"] not in ("url", "html", "js")]
        if not self._ready:
            self._queue.append(msg)
            return
        self._write(msg)

    def _write(self, msg: dict) -> None:
        if self._proc and self._proc.state() == QProcess.Running:
            self._proc.write((json.dumps(msg) + "\n").encode("utf-8"))

    def _read(self) -> None:
        self._buf += bytes(self._proc.readAllStandardOutput())
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("ev") == "hwnd":
                self._embed(int(m["id"]))
            elif m.get("ev") == "loaded":
                self.loadFinished.emit(bool(m.get("ok")))
            elif m.get("ev") == "page" and isinstance(m.get("data"), dict):
                self.pageEvent.emit(m["data"])

    def _embed(self, wid: int) -> None:
        self.child_hwnd = wid
        self._stack.setCurrentWidget(self._slot)
        self._ready = True
        self._send_size()
        queued, self._queue = self._queue, []
        for m in queued:
            self._write(m)

    def _send_size(self) -> None:
        if self._ready:
            self._write({"op": "size", "value": [self._slot.width(), self._slot.height()]})

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        QTimer.singleShot(0, self._send_size)

    def _finished(self, code: int, _status) -> None:
        if self._closing:
            return
        self._ready = False
        self.crash_count += 1
        self._fallen_msg.setText(
            "El visor 3D se cerró por un fallo del controlador de vídeo (la app y tus trabajos siguen bien).\n"
            "Pasa en algunas GPU integradas al dibujar modelos grandes. El modelo se puede exportar igual.")
        self._stack.setCurrentWidget(self._fallen)
        self.crashed.emit(code)

    def restart(self, reload_page: bool = True) -> None:
        """Arranca el visor otra vez, con el fondo y la última página (sin volver a cargar el modelo)."""
        if self._proc and self._proc.state() != QProcess.NotRunning:
            return
        self._queue = []
        self._start()
        if self._bg:
            self._queue.append({"op": "bg", "value": self._bg})
        if reload_page and self._last_url:
            self._queue.append({"op": "url", "value": self._last_url})
        elif reload_page and self._last_html:
            self._queue.append({"op": "html", "value": self._last_html})
        self._stack.setCurrentWidget(self._slot)

    def shutdown(self) -> None:
        self._closing = True
        if self._proc and self._proc.state() != QProcess.NotRunning:
            self._write({"op": "quit"})
            self._proc.closeWriteChannel()
            if not self._proc.waitForFinished(2000):
                self._proc.kill()

    def closeEvent(self, e):  # noqa: N802
        self.shutdown()
        super().closeEvent(e)
