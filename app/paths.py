"""Rutas de la app, tanto en desarrollo como compilada (PyInstaller)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
# Compilada: la carpeta del .exe. Desarrollo: la raíz del proyecto.
ROOT = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent.parent
os.environ.setdefault("CRONO3D_ROOT", str(ROOT))

DATA_DIR = Path(os.environ.get("CRONO3D_DATA", ROOT / "data"))
SETTINGS_FILE = DATA_DIR / "settings.json"  # lo lee también el servidor (server/config.py)
DEFAULT_MODELS_DIR = ROOT / "models"


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def save_setting(key: str, value) -> None:
    data = load_settings()
    if value in (None, ""):
        data.pop(key, None)
    else:
        data[key] = value
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# Carpeta de los modelos de IA: variable de entorno > la elegida en Requisitos > <app>\models.
# Se exporta para que el servidor, los instaladores y el MCP usen la misma.
MODELS_FROM_ENV = bool(os.environ.get("CRONO3D_MODELS")) and not os.environ.get("CRONO3D_MODELS_AUTO")
# Una ruta relativa (p. ej. "..\Models" en un paquete USB) se toma desde la carpeta de la app.
MODELS_DIR = (ROOT / (os.environ.get("CRONO3D_MODELS") if MODELS_FROM_ENV
                      else load_settings().get("models_dir") or DEFAULT_MODELS_DIR)).resolve()
os.environ["CRONO3D_MODELS"] = str(MODELS_DIR)
if not MODELS_FROM_ENV:
    os.environ["CRONO3D_MODELS_AUTO"] = "1"  # puesta por la app: se recalcula al reiniciar
TOOLS_DIR = ROOT / "tools"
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
