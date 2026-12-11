"""«Verificar CUDA»: revisa todo lo que el motor de IA necesita para usar la GPU y dice qué falta.

Driver NVIDIA, CUDA Toolkit (nvcc), Visual Studio C++ con un MSVC que esa CUDA acepte, y el PyTorch
del motor. Si falta CUDA, lo instala con install_base.ps1 (winget, sin tocar el driver).
"""
from __future__ import annotations

import shutil
import threading
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import QDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from . import components as comps
from .base_setup import refresh_path
from .downloads import DownloadManager
from .theme import palette

ICON = {"ok": "✔", "warn": "!", "fail": "✖"}
TASK = "cuda_install"


def diagnose() -> list[tuple[str, str, str]]:
    """(estado, qué, detalle) de cada punto. Tarda unos segundos (nvidia-smi, nvcc, importa torch)."""
    refresh_path()  # ve lo recién instalado sin reiniciar la app
    rows: list[tuple[str, str, str]] = []
    smi = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe"
                                         if Path(r"C:\Windows\System32\nvidia-smi.exe").exists() else None)
    gpu = comps._run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]) if smi else ""
    rows.append(("ok", "GPU y driver", gpu.splitlines()[0]) if gpu else
                ("fail", "GPU y driver", "No responde nvidia-smi: instala el driver NVIDIA desde nvidia.com."))

    cu = comps.cuda_report()
    if cu.nvcc:
        rows.append(("ok", "CUDA Toolkit", f"CUDA {cu.version or '?'} · {cu.nvcc}"))
    else:
        rows.append(("fail", "CUDA Toolkit",
                     f"No encuentro nvcc. Pulsa «Instalar CUDA {comps.CUDA_VERSION}» (no cambia el driver)."))

    if not cu.vs_path:
        rows.append(("fail", "Visual Studio C++",
                     "Faltan las herramientas C++. Usa «Instalar lo básico» en Requisitos."))
    else:
        rows.append(("ok", "Visual Studio C++", f"{cu.vs_path} · MSVC {', '.join(cu.toolsets) or '?'}"))
        if cu.nvcc:
            top = comps.cuda_max_msvc(cu.version)
            if cu.toolset:
                rows.append(("ok", "CUDA + compilador",
                             f"Se compila con MSVC {cu.toolset} (CUDA {cu.version} acepta hasta 14.{top})."))
            else:
                rows.append(("warn", "CUDA + compilador",
                             f"CUDA {cu.version} acepta MSVC hasta 14.{top} y tienes {', '.join(cu.toolsets)}. "
                             "Agrega en el Visual Studio Installer el componente «MSVC v143 - VS 2022 C++ "
                             "x64/x86 build tools (v14.44)» o instala CUDA 12.6."))

    tr = comps.torch_report()
    if not comps.VENV_PY.exists():
        rows.append(("warn", "Motor de IA", "Aún no instalado: después de CUDA, instala «Motor de IA» en Requisitos."))
    elif not tr:
        rows.append(("warn", "Motor de IA", "PyTorch no está instalado en el motor (instálalo o reinténtalo)."))
    else:
        parts = tr.split(" ", 3)
        ver, tcuda, avail = parts[0], parts[1] if len(parts) > 1 else "-", parts[2] if len(parts) > 2 else ""
        name = parts[3] if len(parts) > 3 else ""
        if avail == "True":
            rows.append(("ok", "Motor de IA", f"PyTorch {ver} (CUDA {tcuda}) usa la GPU {name}."))
        else:
            rows.append(("fail", "Motor de IA", f"PyTorch {ver} (CUDA {tcuda}) no ve la GPU."))
    return rows


class CudaCheckDialog(QDialog):
    done = Signal(list)

    def __init__(self, mgr: DownloadManager, theme_getter, parent=None, open_downloads=None):
        super().__init__(parent)
        self.mgr = mgr
        self.theme = theme_getter
        self.open_downloads = open_downloads
        self.rows: list[tuple[str, str, str]] = []
        self.setWindowTitle("Verificar CUDA")
        self.setMinimumWidth(720)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)
        title = QLabel("Verificar CUDA y compilador")
        title.setObjectName("section")
        lay.addWidget(title)
        sub = QLabel("Revisa lo que el motor de IA necesita para usar la GPU: driver, CUDA Toolkit, "
                     "Visual Studio C++ compatible y PyTorch.")
        sub.setObjectName("muted")
        sub.setWordWrap(True)
        lay.addWidget(sub)
        self.body = QWidget()
        self.grid = QGridLayout(self.body)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(12)
        lay.addWidget(self.body)
        btns = QHBoxLayout()
        self.btn_install = QPushButton(f"Instalar CUDA {comps.CUDA_VERSION}")
        self.btn_install.setObjectName("primary")
        self.btn_install.setToolTip("Lo baja con winget: sólo el compilador y librerías, sin cambiar el driver. "
                                    "Windows pedirá permiso de administrador.")
        self.btn_install.clicked.connect(self.install)
        self.btn_install.hide()
        nv = QPushButton("Página de NVIDIA")
        nv.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(comps.CUDA_URL)))
        self.btn_copy = QPushButton("Copiar informe")
        self.btn_copy.clicked.connect(self.copy)
        self.btn_again = QPushButton("Volver a verificar")
        self.btn_again.clicked.connect(self.check)
        close = QPushButton("Cerrar")
        close.clicked.connect(self.close)
        for b in (self.btn_install, nv, self.btn_copy):
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(self.btn_again)
        btns.addWidget(close)
        lay.addLayout(btns)
        self.done.connect(self._show)
        self.check()

    def check(self) -> None:
        self.btn_again.setEnabled(False)
        self._clear()
        self.grid.addWidget(QLabel("Verificando… (unos segundos)"), 0, 0)
        threading.Thread(target=lambda: self.done.emit(diagnose()), daemon=True).start()

    def _clear(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w:
                w.deleteLater()

    def _show(self, rows: list) -> None:
        self.rows = rows
        self._clear()
        p = palette(self.theme())
        color = {"ok": p["ok"], "warn": p["warn"], "fail": p["err"]}
        for r, (st, name, detail) in enumerate(rows):
            ic = QLabel(ICON[st])
            ic.setStyleSheet(f"color:{color[st]}; font-size:14pt; font-weight:700;")
            ic.setFixedWidth(22)
            nm = QLabel(name)
            nm.setStyleSheet("font-weight:600;")
            dt = QLabel(detail)
            dt.setObjectName("muted")
            dt.setWordWrap(True)
            dt.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.grid.addWidget(ic, r, 0)
            self.grid.addWidget(nm, r, 1)
            self.grid.addWidget(dt, r, 2)
        self.grid.setColumnStretch(2, 1)
        missing_cuda = any(n == "CUDA Toolkit" and s == "fail" for s, n, _ in rows)
        t = self.mgr.tasks.get(TASK)
        busy = bool(t and t.active)
        self.btn_install.setVisible(missing_cuda or busy)
        self.btn_install.setEnabled(not busy)
        self.btn_install.setText("Instalando CUDA… (ver Descargas)" if busy else f"Instalar CUDA {comps.CUDA_VERSION}")
        self.btn_again.setEnabled(True)
        self.adjustSize()

    def copy(self) -> None:
        text = "\n".join(f"[{ICON[s]}] {n}: {d}" for s, n, d in self.rows)
        QGuiApplication.clipboard().setText(text)
        self.btn_copy.setText("Copiado ✓")

    def install(self) -> None:
        t = self.mgr.tasks.get(TASK)
        if not (t and t.active):
            self.mgr.enqueue(comps.Component(
                id=TASK, name=f"CUDA Toolkit {comps.CUDA_VERSION}",
                description="Se instala con winget (sin cambiar el driver)", kind="env",
                estimate_bytes=int(3 * comps.GB), needed_for="Motor de IA", recommended=False,
                script="install_base.ps1", script_args=["-Items", "cuda"]))
        self.btn_install.setEnabled(False)
        self.btn_install.setText("Instalando CUDA… (ver Descargas)")
        if self.open_downloads:
            self.open_downloads()
