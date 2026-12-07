"""Llama a Blender en modo consola (sin ventana) para FBX, remesh quad y rig."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from . import config

# Desde config.ROOT: en el exe los módulos van compilados y los scripts quedan en <exe>/server.
SCRIPTS = config.ROOT / "server" / "blender_scripts"


def available() -> bool:
    return config.find_blender() is not None


def run(script: str, args: dict, timeout: int = 900) -> dict:
    blender = config.find_blender()
    if not blender:
        raise RuntimeError(
            "Blender no está instalado. Instálalo (4.2 o superior) o define CRONO3D_BLENDER con la ruta a blender.exe."
        )
    cmd = [
        blender, "--background", "--factory-startup", "--python", str(SCRIPTS / script),
        "--", json.dumps(args),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace")
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith("CRONO3D_RESULT "):
            result = json.loads(line[len("CRONO3D_RESULT "):])
    if proc.returncode != 0 or result is None or not result.get("ok"):
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-25:])
        msg = (result or {}).get("error", "Blender falló")
        raise RuntimeError(f"{msg}\n{tail}")
    return result
