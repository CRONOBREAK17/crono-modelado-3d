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


@app.get("/jobs/{job_id}/thumb")
def job_thumb(job_id: str):
    """Miniatura del trabajo (modelo dibujado o su imagen) para las tarjetas del historial."""
    from .pipelines.thumbnail import thumbnail

    job = manager.get(job_id)
    if not job:
        raise HTTPException(404, "No existe")
    out = thumbnail(job.dir, job.outputs, config.JOBS_DIR) if job.status == "done" else None
    if out is None:
        from .pipelines.thumbnail import source_for

        src = source_for(job.dir, {}, config.JOBS_DIR)   # en cola o fallido: la imagen de entrada si hay
        if src is None:
            raise HTTPException(404, "Sin miniatura")
        return FileResponse(src[1], headers={"Cache-Control": "no-store"})
    return FileResponse(out, headers={"Cache-Control": "no-store"})


@app.get("/files/{rel_path:path}")
def get_file(rel_path: str):
    path = (config.JOBS_DIR / rel_path).resolve()
    if config.JOBS_DIR.resolve() not in path.parents or not path.is_file():
        raise HTTPException(404, "No existe")
    return FileResponse(path)


# ----------------------------------------------------------- VTuber en vivo
from fastapi import WebSocket, WebSocketDisconnect  # noqa: E402


@app.get("/vtuber/devices")
def vtuber_devices():
    from . import tracking

    try:
        cams = tracking.list_cameras()
    except Exception as exc:  # noqa: BLE001
        cams, err = [], str(exc)
    else:
        err = ""
    return {"cameras": cams, "mics": tracking.list_mics(), "error": err}


@app.post("/vtuber/track")
def vtuber_track(config_json: str = Form("{}")):
    """{"camera": 0 | -1 (sin cámara), "mic": true, "mic_device": índice, "fps": 30, "width": 640}"""
    from . import tracking

    try:
        c = json.loads(config_json or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"No es JSON: {exc}") from exc
    cam = c.get("camera", 0)
    return tracking.TRACKER.start(camera=None if cam is None else int(cam), mic=bool(c.get("mic", True)),
                                  mic_device=c.get("mic_device"), width=int(c.get("width") or 640),
                                  fps=int(c.get("fps") or 30))


@app.post("/vtuber/stop")
def vtuber_stop():
    from . import tracking

    return tracking.TRACKER.stop()


@app.get("/vtuber/check")
def vtuber_check():
    """Qué tiene y qué le falta a este servidor para cada forma de crear un VTuber."""
    from .pipelines import vtuber_requirements

    return vtuber_requirements()


@app.post("/vtuber/calibrate")
def vtuber_calibrate():
    from . import tracking

    return tracking.TRACKER.calibrate()


@app.get("/vtuber/status")
def vtuber_status():
    from . import tracking

    seq, state = tracking.TRACKER.snapshot()
    return {**tracking.TRACKER.status, "state": state}


@app.websocket("/vtuber/ws")
async def vtuber_ws(ws: WebSocket):
    """Manda el último estado del seguimiento ~30 veces por segundo a cada visor conectado."""
    import asyncio

    from . import tracking

    await ws.accept()
    last = -1
    try:
        while True:
            seq, state = tracking.TRACKER.snapshot()
            if seq != last and tracking.TRACKER.status.get("running"):
                await ws.send_text(json.dumps(state))
                last = seq
            await asyncio.sleep(1 / 60)
    except (WebSocketDisconnect, RuntimeError):
        pass


from fastapi.staticfiles import StaticFiles  # noqa: E402

app.mount("/viewer", StaticFiles(directory=config.ROOT / "viewer", html=True), name="viewer")


def main() -> None:
    import uvicorn

    print(f"CRONO MODELADO 3D servidor en http://{config.HOST}:{config.PORT}")
    print(f"Modo: {config.BACKEND_MODE} | GPU: {gpu_info()} | Blender: {blender_ops.available()}")
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning")


if __name__ == "__main__":
    main()
