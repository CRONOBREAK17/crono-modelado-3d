"""«Instalar lo básico»: revisa qué tiene la PC y descarga desde internet lo que falta para usar la app,
sin los modelos de IA. Ventana con cada pieza: ya instalada, instalándose, falta o no aplica.

Piezas:
  - Con GPU NVIDIA: Git, Visual Studio C++ y CUDA 12.4 (install_base.ps1, con winget), Blender portátil
    y el «Motor de IA» (setup_gpu.ps1, PyTorch CUDA y librerías; espera a los programas anteriores).
  - Sin NVIDIA: Blender portátil y el «Motor de IA sin GPU» (setup_cpu.ps1).
"""
from __future__ import annotations

import os
import shutil
import threading
from dataclasses import dataclass

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout,
                               QWidget)

from . import components as comps
from .downloads import DownloadManager

PREREQ_TASK = "base_prereqs"


def refresh_path() -> None:
    """Lo que se instala con winget escribe su ruta en el registro: se suma al PATH de la app para
    detectarlo sin reiniciarla."""
    if os.name != "nt":
        return
    import winreg

    parts = os.environ.get("PATH", "").split(os.pathsep)
    for root, key in ((winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                      (winreg.HKEY_CURRENT_USER, "Environment")):
        try:
            with winreg.OpenKey(root, key) as k:
                for name in ("Path", "CUDA_PATH"):
                    try:
                        val = os.path.expandvars(winreg.QueryValueEx(k, name)[0])
                    except OSError:
                        continue
                    if name == "CUDA_PATH":
                        os.environ.setdefault("CUDA_PATH", val)
                    else:
                        parts += [p for p in val.split(os.pathsep) if p and p not in parts]
        except OSError:
            continue
    os.environ["PATH"] = os.pathsep.join(parts)


@dataclass
class Piece:
    id: str
    name: str
    what: str
    state: str  # ok | missing | na
    detail: str = ""
    task: str = ""  # id de la tarea de Descargas que lo instala


def has_nvidia() -> bool:
    smi = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe"
                                         if os.path.exists(r"C:\Windows\System32\nvidia-smi.exe") else None)
    return bool(smi and comps._run([smi, "-L"]).strip())


def survey() -> list[Piece]:
    """Qué tiene ya la PC. Tarda un par de segundos (ejecuta nvidia-smi, vswhere, git…)."""
    refresh_path()
    checks = {c.name: c for c in comps.system_checks()}
    gpu = has_nvidia()
    pieces = [Piece("gpu", "GPU NVIDIA y driver", "Para generar rápido con IA",
                    "ok" if gpu else "na", checks["GPU NVIDIA"].detail if gpu else
                    "No hay GPU NVIDIA: se instala el motor para CPU (más lento). El driver se instala desde "
                    "nvidia.com, no desde aquí.")]
    for cid, name, what in (("git", "Git", "Descarga el código de algunos modelos"),
                            ("vs", "Visual Studio C++", "Compila las extensiones de textura"),
                            ("cuda", "CUDA Toolkit 12.4", "Compila y corre la IA en la GPU")):
        key = {"git": "Git", "vs": "Visual Studio C++", "cuda": "CUDA Toolkit"}[cid]
        c = checks[key]
        if not gpu:
            pieces.append(Piece(cid, name, what, "na", "Sólo hace falta con GPU NVIDIA"))
        else:
            pieces.append(Piece(cid, name, what, "ok" if c.status == "ok" else "missing", c.detail, PREREQ_TASK))
    bl = comps.by_id("blender")
    pieces.append(Piece("blender", "Blender 4.2 portátil", "Rig, animación, FBX y retopología",
                        "ok" if bl.installed() else "missing", checks["Blender"].detail, "blender"))
    eng = comps.by_id("env" if gpu else "cpu")
    pieces.append(Piece("engine", "Motor de IA" + ("" if gpu else " sin GPU"),
                        "Python, PyTorch y librerías (sin modelos)",
                        "ok" if eng.installed() else "missing",
                        "Instalado" if eng.installed() else
                        ("~6 GB; usa Git, Visual Studio y CUDA" if gpu else "~2 GB"), eng.id))
    return pieces


def enqueue_missing(mgr: DownloadManager, pieces: list[Piece]) -> list[str]:
    """Pone en Descargas lo que falta, en orden: programas -> Blender -> motor. Devuelve los ids de tarea."""
    started = []
    need = [p for p in pieces if p.state == "missing"]
    prereqs = [p.id for p in need if p.task == PREREQ_TASK]
    if prereqs:
        t = mgr.tasks.get(PREREQ_TASK)
        if not (t and t.active):
            mgr.enqueue(comps.Component(
                id=PREREQ_TASK, name="Programas base (Git, Visual Studio C++, CUDA 12.4)",
                description="Se instalan con winget", kind="env", estimate_bytes=int(6 * comps.GB),
                needed_for="Motor de IA", recommended=False, script="install_base.ps1",
                script_args=["-Items", ",".join(prereqs)]))
        started.append(PREREQ_TASK)
    for p in need:
        if p.task in ("blender", "env", "cpu"):
            comp = comps.by_id(p.task)
            if p.task == "env" and prereqs:
                comp.wait_for = [PREREQ_TASK]
            t = mgr.tasks.get(comp.id)
            if not (t and t.active):
                mgr.enqueue(comp)
            started.append(comp.id)
    return started


ICON = {"ok": "✔", "missing": "○", "na": "—", "working": "⚙", "queued": "⏳︎", "error": "✖"}


class PieceRow(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        top = QHBoxLayout()
        self.title = QLabel()
        self.title.setStyleSheet("font-weight:600;")
        self.state = QLabel()
        top.addWidget(self.title, 1)
        top.addWidget(self.state)
        lay.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setMaximumHeight(10)
        self.bar.setTextVisible(False)
        lay.addWidget(self.bar)
        self.info = QLabel()
        self.info.setObjectName("muted")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

    def show_piece(self, p: Piece, mgr: DownloadManager) -> None:
        t = mgr.tasks.get(p.task) if p.task else None
        state, text, info = p.state, {"ok": "Ya instalado", "missing": "Falta", "na": "No aplica"}[p.state], p.detail
        if p.state == "missing" and t is not None:
            if t.status == "completado":
                state, text = "ok", "Instalado ahora"
            elif t.status == "en cola":
                state, text = "queued", "En cola"
                info = t.message or "Espera su turno"
            elif t.active:
                state, text = "working", "Instalando…"
                info = f"Paso: {t.message}" if t.message else p.what
            elif t.status in ("error", "cancelado", "pausado"):
                state, text = "error", t.status.capitalize()
                info = t.message
        self.title.setText(f"{ICON[state]}  {p.name}")
        self.state.setText(text)
        self.bar.setVisible(state in ("working", "queued"))
        if t is not None and state == "working":
            self.bar.setValue(int(t.progress * 1000))
        self.info.setText(f"{p.what}. {info}" if info else p.what)


class BaseSetupDialog(QDialog):
    """Ventana flotante: lo que ya hay, lo que falta y lo que se está instalando."""

    surveyed = Signal(list)

    def __init__(self, mgr: DownloadManager, parent=None, open_downloads=None):
        super().__init__(parent)
        self.mgr = mgr
        self.open_downloads = open_downloads
        self.pieces: list[Piece] = []
        self.setWindowTitle("Instalar lo básico")
        self.setWindowFlag(Qt.Tool, True)
        self.resize(560, 560)
        lay = QVBoxLayout(self)
        head = QLabel("Instalar lo básico")
        head.setObjectName("title")
        lay.addWidget(head)
        sub = QLabel("Revisa qué tiene esta PC y baja de internet lo que falta para usar la app. No descarga los "
                     "modelos de IA: ésos se eligen en la tabla de Requisitos.")
        sub.setObjectName("subtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)
        self.summary = QLabel("Revisando tu PC…")
        self.summary.setObjectName("muted")
        lay.addWidget(self.summary)
        self.rows_box = QWidget()
        self.rows_lay = QVBoxLayout(self.rows_box)
        self.rows_lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.rows_box, 1)
        self.note = QLabel("Windows puede pedir permiso de administrador para Git, Visual Studio y CUDA: acepta "
                           "cada ventana. Todo junto tarda de 30 a 60 minutos según tu internet.")
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        btns = QHBoxLayout()
        self.btn_check = QPushButton("Volver a revisar")
        self.btn_check.clicked.connect(self.check)
        self.btn_dl = QPushButton("Ver en Descargas")
        self.btn_dl.clicked.connect(lambda: self.open_downloads and self.open_downloads())
        self.btn_go = QPushButton("Instalar lo que falta")
        self.btn_go.setObjectName("primary")
        self.btn_go.clicked.connect(self.install)
        btns.addWidget(self.btn_check)
        btns.addWidget(self.btn_dl)
        btns.addStretch(1)
        btns.addWidget(self.btn_go)
        lay.addLayout(btns)
        self.rows: list[PieceRow] = []
        self.surveyed.connect(self._show)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(500)
        self._was_active = False
        self.check()

    def check(self) -> None:
        self.summary.setText("Revisando tu PC…")
        self.btn_go.setEnabled(False)
        threading.Thread(target=lambda: self.surveyed.emit(survey()), daemon=True).start()

    def _show(self, pieces: list) -> None:
        self.pieces = pieces
        while len(self.rows) < len(pieces):
            r = PieceRow()
            self.rows.append(r)
            self.rows_lay.addWidget(r)
        self.refresh()

    def _tasks(self):
        return [self.mgr.tasks[p.task] for p in self.pieces if p.task and p.task in self.mgr.tasks]

    def refresh(self) -> None:
        if not self.pieces:
            return
        for row, p in zip(self.rows, self.pieces):
            row.show_piece(p, self.mgr)
        missing = [p for p in self.pieces if p.state == "missing"]
        active = any(t.active for t in self._tasks() if t.comp.id in {p.task for p in missing})
        if active:
            self.summary.setText("Instalando… puedes cerrar esta ventana: sigue en segundo plano.")
        elif missing:
            self.summary.setText(f"Falta{'n' if len(missing) > 1 else ''} {len(missing)}: "
                                 + ", ".join(p.name for p in missing))
        else:
            self.summary.setText("Todo lo básico está instalado. Ahora elige los modelos en Requisitos.")
        self.btn_go.setEnabled(bool(missing) and not active)
        if self._was_active and not active:
            self.check()  # al terminar, volver a revisar de verdad
        self._was_active = active

    def install(self) -> None:
        if not self.pieces:
            return
        enqueue_missing(self.mgr, self.pieces)
        self.refresh()
