"""UniRig (VAST-AI): esqueleto y pesos con IA para cualquier forma.

Corre en su propio entorno (.venv_unirig, Python 3.11) instalado por setup_unirig.ps1.
Se llama a sus scripts oficiales con el bash de Git para Windows:
  1. generate_skeleton.sh  -> esqueleto (FBX)
  2. generate_skin.sh      -> pesos (FBX)
  3. merge.sh              -> GLB final con la malla original, esqueleto y pesos
Sus scripts no admiten rutas con espacios, así que se trabaja en una carpeta sin espacios.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .. import config

REPO = config.ROOT / "vendor" / "UniRig"
VENV = config.ROOT / ".venv_unirig"
PY = VENV / "Scripts" / "python.exe"
MARKER = VENV / "crono3d_unirig.json"


def available() -> bool:
    return MARKER.exists() and PY.exists() and REPO.exists()


def _work_dir(job_id: str) -> Path:
    candidates = [os.environ.get("CRONO3D_UNIRIG_WORK"), "C:/crono3d_work" if os.name == "nt" else None,
                  tempfile.gettempdir()]
    for base in filter(None, candidates):
        if " " not in str(base):
            d = Path(base) / job_id
            d.mkdir(parents=True, exist_ok=True)
            return d
    raise RuntimeError("No hay una carpeta temporal sin espacios. Define CRONO3D_UNIRIG_WORK (por ejemplo C:/crono3d_work).")


def _env() -> dict:
    env = os.environ.copy()
    env["PATH"] = str(VENV / "Scripts") + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(VENV)
    env["HF_HOME"] = str(config.MODELS_DIR / "hf")
    env["PYTHONUTF8"] = "1"
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    return env


def rig(ctx, mesh_path: Path, out_glb: Path, seed: int = 12345) -> Path:
    if not available():
        raise RuntimeError("Falta UniRig. Instálalo en Requisitos (\"UniRig — rig con IA\").")
    bash = json.loads(MARKER.read_text(encoding="utf-8")).get("bash") or shutil.which("bash")
    if not bash or not Path(bash).exists():
        raise RuntimeError("No encuentro bash.exe de Git para Windows; reinstala UniRig desde Requisitos.")
    work = _work_dir(ctx.job.id)
    src = work / f"input{mesh_path.suffix.lower()}"
    shutil.copy(mesh_path, src)
    skel, skin, rigged = work / "skeleton.fbx", work / "skin.fbx", work / "rigged.glb"
    p = lambda x: x.as_posix()  # noqa: E731
    steps = [
        (0.15, "Prediciendo el esqueleto (UniRig)", "generate_skeleton.sh",
         ["--input", p(src), "--output", p(skel), "--seed", str(seed)], skel),
        (0.5, "Calculando los pesos de la piel (UniRig)", "generate_skin.sh",
         ["--input", p(skel), "--output", p(skin)], skin),
        (0.85, "Uniendo esqueleto, pesos y malla", "merge.sh",
         ["--source", p(skin), "--target", p(src), "--output", p(rigged)], rigged),
    ]
    for frac, msg, script, args, expected in steps:
        ctx.progress(frac, msg)
        proc = subprocess.run([bash, f"launch/inference/{script}", *args], cwd=str(REPO), env=_env(),
                              capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=3600, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        if proc.returncode != 0 or not expected.exists():
            tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-20:])
            raise RuntimeError(f"UniRig falló en {script}:\n{tail}")
    shutil.copy(rigged, out_glb)
    shutil.rmtree(work, ignore_errors=True)
    return out_glb
