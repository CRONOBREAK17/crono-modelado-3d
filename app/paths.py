"""Rutas de la app, tanto en desarrollo como compilada (PyInstaller)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
# Compilada: la carpeta del .exe. Desarrollo: la raíz del proyecto.
ROOT = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent.parent
os.environ.setdefault("CRONO3D_ROOT", str(ROOT))

MODELS_DIR = Path(os.environ.get("CRONO3D_MODELS", ROOT / "models"))
TOOLS_DIR = ROOT / "tools"
DATA_DIR = Path(os.environ.get("CRONO3D_DATA", ROOT / "data"))
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
GPU_MARKER = ROOT / ".venv" / "crono3d_gpu.json"
CPU_PY = ROOT / ".venv_cpu" / "Scripts" / "python.exe"
CPU_MARKER = ROOT / ".venv_cpu" / "crono3d_cpu.json"


def asset(name: str) -> Path:
    """Archivo empaquetado con la app (icono, etc.)."""
    base = Path(getattr(sys, "_MEIPASS", ROOT))
    for p in (base / "app" / name, ROOT / "app" / name):
        if p.exists():
            return p
    return ROOT / "app" / name
