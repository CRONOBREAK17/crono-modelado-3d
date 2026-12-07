"""Informes de error: ventana con el detalle, botón para copiarlo y archivo en data/crash/.

Cubre:
  - Excepciones de Python en la interfaz o en hilos (sys.excepthook / threading.excepthook).
  - Cierres de golpe (fallo nativo de Qt, del visor o de la GPU): faulthandler escribe el volcado
    y, al abrir la app otra vez, se muestra lo que pasó.
  - Caída del servidor local y trabajos que fallan (los llama main.py).
"""
from __future__ import annotations

import datetime as dt
import faulthandler
import os
import platform
import sys
import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout,
)

APP = "CRONO MODELADO 3D"
_state: dict = {"dir": None, "native": None, "marker": None, "context": None, "open": 0}


def crash_dir() -> Path:
    return _state["dir"] or Path.cwd()


def _system_info() -> str:
    lines = [
        f"Fecha: {dt.datetime.now():%Y-%m-%d %H:%M:%S}",
        f"App: {APP} ({'exe' if getattr(sys, 'frozen', False) else 'desarrollo'})",
        f"Windows: {platform.platform()}",
        f"Python: {sys.version.split()[0]}",
        f"CPU: {platform.processor() or '?'}",
    ]
    ctx = _state.get("context")
    if callable(ctx):
        try:
            lines += [f"{k}: {v}" for k, v in (ctx() or {}).items()]
        except Exception:  # noqa: BLE001
            pass
    return "\n".join(lines)


def tail(path: Path, n: int = 60) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def build_report(title: str, detail: str, extra: dict[str, str] | None = None) -> str:
    parts = [f"=== {title} ===", "", detail.strip(), "", "--- Sistema ---", _system_info()]
    for name, text in (extra or {}).items():
        if text and text.strip():
            parts += ["", f"--- {name} ---", text.rstrip()]
    return "\n".join(parts) + "\n"


def save_report(report: str, kind: str = "error") -> Path:
    d = crash_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{kind}_{dt.datetime.now():%Y%m%d_%H%M%S}.txt"
    path.write_text(report, encoding="utf-8")
    return path


class CrashDialog(QDialog):
    def __init__(self, title: str, summary: str, report: str, path: Path | None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{APP} — {title}")
        self.setMinimumSize(720, 480)
        self.report = report
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(10)
        k = QLabel("ALGO SALIÓ MAL")
        k.setObjectName("kicker")
        t = QLabel(title)
        t.setObjectName("paneTitle")
        s = QLabel(summary)
        s.setWordWrap(True)
        s.setObjectName("paneSub")
        hint = QLabel("Pulsa «Copiar informe» y pégalo en el chat con Claude para que te diga qué es y cómo "
                      "arreglarlo." + (f"<br>También se guardó en <b>{path}</b>." if path else ""))
        hint.setWordWrap(True)
        hint.setTextFormat(Qt.RichText)
        box = QPlainTextEdit(report)
        box.setReadOnly(True)
        box.setLineWrapMode(QPlainTextEdit.NoWrap)
        for wdg in (k, t, s, hint, box):
            lay.addWidget(wdg)
        row = QHBoxLayout()
        copy = QPushButton("Copiar informe")
        copy.setObjectName("primary")
        copy.setMinimumHeight(36)
        copy.clicked.connect(lambda: (QGuiApplication.clipboard().setText(self.report),
                                      copy.setText("Copiado ✓")))
        folder = QPushButton("Abrir carpeta")
        folder.setEnabled(path is not None)
        folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(crash_dir()))))
        close = QPushButton("Cerrar")
        close.clicked.connect(self.accept)
        row.addWidget(copy)
        row.addWidget(folder)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)


def show_error(title: str, summary: str, detail: str, extra: dict[str, str] | None = None,
               kind: str = "error", parent=None) -> Path | None:
    """Guarda el informe y abre la ventana (no bloquea si ya hay demasiadas abiertas)."""
    report = build_report(title, detail, extra)
    try:
        path = save_report(report, kind)
    except OSError:
        path = None
    app = QApplication.instance()
    if app is None or _state["open"] >= 3:
        sys.stderr.write(report)
        return path
    dlg = CrashDialog(title, summary, report, path, parent or app.activeWindow())
    _state["open"] += 1
    dlg.finished.connect(lambda *_: _state.__setitem__("open", _state["open"] - 1))
    dlg.setAttribute(Qt.WA_DeleteOnClose)
    dlg.show()
    dlg.raise_()
    return path


class _Bridge(QObject):
    """Lleva las excepciones de otros hilos al hilo de la interfaz."""
    error = Signal(str, str)


_bridge: _Bridge | None = None


def _python_error(etype, value, tb):
    if issubclass(etype, KeyboardInterrupt):
        sys.__excepthook__(etype, value, tb)
        return
    text = "".join(traceback.format_exception(etype, value, tb))
    if _bridge is not None:
        _bridge.error.emit(f"{etype.__name__}: {value}", text)
    else:
        sys.__excepthook__(etype, value, tb)


def install(data_dir: Path, context=None) -> None:
    """Activa los informes. Llamar después de crear QApplication."""
    global _bridge
    _state["dir"] = Path(data_dir) / "crash"
    _state["dir"].mkdir(parents=True, exist_ok=True)
    _state["context"] = context
    _bridge = _Bridge()
    _bridge.error.connect(lambda summary, text: show_error(
        "Error en la aplicación", summary, text, kind="error"))
    sys.excepthook = _python_error
    threading.excepthook = lambda a: _python_error(a.exc_type, a.exc_value, a.exc_traceback)

    # Cierres de golpe: volcado nativo + marca de "la app está abierta".
    native = _state["dir"] / "native_last.log"
    marker = _state["dir"] / "running.flag"
    previous = native.read_text(encoding="utf-8", errors="replace") if native.exists() else ""
    unclean = marker.exists()
    _state["native"] = open(native, "w", encoding="utf-8")  # noqa: SIM115
    faulthandler.enable(_state["native"], all_threads=True)
    marker.write_text(str(os.getpid()), encoding="utf-8")
    _state["marker"] = marker
    if unclean:
        detail = previous.strip() or ("No quedó volcado de Python: el cierre vino de Qt/QtWebEngine, del "
                                      "controlador de vídeo o de que se cerrara el proceso a la fuerza.")
        server_log = Path(data_dir) / "server.log"
        QTimer.singleShot(1500, lambda: show_error(
            "La app se cerró de golpe la última vez",
            "La sesión anterior terminó sin cerrarse bien. Abajo está lo que quedó registrado.",
            detail, {"Últimas líneas del servidor (server.log)": tail(server_log)}, kind="cierre"))


def mark_clean_exit() -> None:
    """Al cerrar normal: borra la marca para no avisar en el próximo arranque."""
    try:
        faulthandler.disable()
        if _state["native"]:
            _state["native"].close()
        if _state["marker"]:
            _state["marker"].unlink(missing_ok=True)
    except OSError:
        pass
