"""Servidor local CRONO MODELADO 3D (FastAPI).

Arranque:  python -m server.main
La app de escritorio habla con este servidor por HTTP, así la UI puede
correr en otra máquina de la red (ej. laptop) y los modelos en la PC con GPU.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from . import blender_ops, config, profiles
from .gpu import gpu_info
from .jobs import JobManager
from .pipelines import RUNNERS

app = FastAPI(title="CRONO MODELADO 3D", version="0.1.0")
manager = JobManager(RUNNERS)

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


@app.get("/health")
def health():
    info = gpu_info()
    mode = config.BACKEND_MODE
    effective = "mock" if mode == "mock" or not info.get("cuda") else "gpu"
    cpu = {}
    if effective == "mock" and mode != "mock":
        from .pipelines import cpu_models as cm

        cpu = {"engine": cm.available(), "triposr": cm.weights_ready(), "sdturbo": cm.turbo_ready()}
        if cpu["engine"] and cpu["triposr"]:
            effective = "cpu"
    return {
        "cpu": cpu,
        "ok": True,
        "backend_mode": mode,
        "effective": effective,
        "gpu": info,
        "profile": profiles.active(),
        "models_dir": str(config.MODELS_DIR),
        "blender": config.find_blender(),
        "kinds": list(RUNNERS),
    }


@app.post("/jobs")
async def create_job(
    kind: str = Form(...),
    params: str = Form("{}"),
    files: list[UploadFile] = File(default=[]),
):
    if kind not in RUNNERS:
        raise HTTPException(400, f"Tipo desconocido: {kind}")
    try:
        p = json.loads(params or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"params no es JSON: {exc}") from exc

    job_id = manager.new_id()
    job_dir = config.JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        name = _SAFE.sub("_", Path(f.filename or "file").name)
        dest = job_dir / f"in_{name}"
        n = 1
        while dest.exists():  # dos vistas pueden llamarse igual (frente.png de carpetas distintas)
            dest = job_dir / f"in_{n}_{name}"
            n += 1
        dest.write_bytes(await f.read())
        saved.append(dest)
        key = "image" if kind == "texture" and dest.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else "input"
        if dest.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".wmv"):
            key = "video"
        p.setdefault(key, dest.name)
    # Varias vistas: "view_order" dice qué archivo es cada vista, en el orden en que se subieron.
    order = p.pop("view_order", None)
    if order:
        p["views"] = {v: d.name for v, d in zip(order, saved)}
        if "front" in p["views"]:
            p["input"] = p["views"]["front"]
    job = manager.submit(kind, p, job_id=job_id)
    return job.to_dict()


@app.post("/edits")
async def upload_edit(manifest: str = Form(...), files: list[UploadFile] = File(default=[])):
    """El visor sube aquí lo que pintaste o esculpiste; luego la app crea el trabajo «edit» con este id."""
    import uuid

    try:
        man = json.loads(manifest)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"manifest no es JSON: {exc}") from exc
    eid = uuid.uuid4().hex[:12]
    d = config.DATA_DIR / "edits" / eid
    d.mkdir(parents=True, exist_ok=True)
    for f in files:
        (d / _SAFE.sub("_", Path(f.filename or "file").name)).write_bytes(await f.read())
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return {"id": eid}


@app.get("/jobs")
def list_jobs(limit: int = 100):
    return [j.to_dict() for j in manager.list()[:limit]]


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = manager.get(job_id)
    if not job:
        raise HTTPException(404, "No existe")
    return job.to_dict()


@app.get("/files/{rel_path:path}")
def get_file(rel_path: str):
    path = (config.JOBS_DIR / rel_path).resolve()
    if config.JOBS_DIR.resolve() not in path.parents or not path.is_file():
        raise HTTPException(404, "No existe")
    return FileResponse(path)


from fastapi.staticfiles import StaticFiles  # noqa: E402

app.mount("/viewer", StaticFiles(directory=config.ROOT / "viewer", html=True), name="viewer")


def main() -> None:
    import uvicorn

    print(f"CRONO MODELADO 3D servidor en http://{config.HOST}:{config.PORT}")
    print(f"Modo: {config.BACKEND_MODE} | GPU: {gpu_info()} | Blender: {blender_ops.available()}")
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning")


if __name__ == "__main__":
    main()
