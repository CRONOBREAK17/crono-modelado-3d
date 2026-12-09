"""Configuración del servidor CRONO MODELADO 3D.

Todo se puede sobrescribir con variables de entorno para no tocar código
al mover la app entre la laptop (sin GPU) y la PC con la RTX 3060.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(os.environ.get("CRONO3D_ROOT") or Path(__file__).resolve().parent.parent)
DATA_DIR = Path(os.environ.get("CRONO3D_DATA", ROOT / "data"))
JOBS_DIR = DATA_DIR / "jobs"
SETTINGS_FILE = DATA_DIR / "settings.json"


def _load_settings() -> dict:
    """Ajustes que elige el usuario en la app (carpeta de modelos, perfil de GPU)."""
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


SETTINGS = _load_settings()
# Orden: variable de entorno > carpeta elegida en Requisitos > <app>/models
# Una ruta relativa (p. ej. "..\Models" en un paquete USB) se toma desde la carpeta de la app.
MODELS_DIR = (ROOT / (os.environ.get("CRONO3D_MODELS") or SETTINGS.get("models_dir") or "models")).resolve()

# "auto" = usa GPU si hay CUDA, si no cae a modo simulado.
# "mock" = fuerza modo simulado (sirve para probar UI sin GPU).
# "gpu"  = exige GPU; falla si no hay CUDA.
BACKEND_MODE = os.environ.get("CRONO3D_BACKEND", "auto").lower()

HOST = os.environ.get("CRONO3D_HOST", "127.0.0.1")
PORT = int(os.environ.get("CRONO3D_PORT", "8765"))

# Descarga a RAM del modelo de textura. Por defecto lo decide el perfil de VRAM
# (server/profiles.py); CRONO3D_LOW_VRAM=0/1 lo fuerza.
_lv = os.environ.get("CRONO3D_LOW_VRAM")
LOW_VRAM_ENV: bool | None = None if _lv is None else _lv == "1"


def find_blender() -> str | None:
    env = os.environ.get("CRONO3D_BLENDER")
    if env and Path(env).exists():
        return env
    portable = sorted((ROOT / "tools").glob("blender-*/blender.exe"))
    if portable:
        return str(portable[-1])
    found = shutil.which("blender")
    if found:
        return found
    base = Path(r"C:\Program Files\Blender Foundation")
    if base.exists():
        candidates = sorted(base.glob("Blender*/blender.exe"), reverse=True)
        if candidates:
            return str(candidates[0])
    return None


for d in (DATA_DIR, JOBS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Los pesos de Hugging Face se guardan dentro de la carpeta de la app
# (no en C:\Users\...\.cache) para poder moverla o borrarla completa.
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))
os.environ.setdefault("U2NET_HOME", str(MODELS_DIR / "rembg"))
# Hunyuan3D busca sus pesos en HY3DGEN_MODELS/<repo>/<subcarpeta>: la app los
# descarga justo ahí desde la pantalla de Requisitos.
os.environ.setdefault("HY3DGEN_MODELS", str(MODELS_DIR))


def local_model(repo: str) -> str:
    """Ruta local del repo si ya se descargó; si no, el id para bajarlo de Hugging Face."""
    path = MODELS_DIR / repo
    return str(path) if path.exists() else repo
