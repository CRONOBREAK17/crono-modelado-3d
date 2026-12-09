"""Servidor MCP de CRONO MODELADO 3D: deja que Claude (Desktop o Code) use la app.

Habla por stdio con Claude y por HTTP con el servidor local de la app (127.0.0.1:8765).
Si el servidor no está abierto, lo arranca en segundo plano (con el motor GPU o CPU si está
instalado; si no, en modo simulado).

Arranque:
  compilado:   "CRONO MODELADO 3D.exe" --mcp
  desarrollo:  python run_app.py --mcp
Variables: CRONO3D_URL (otro servidor, ej. la PC con la RTX 3060 en la red).
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import Context, MCPServer

from app.paths import CPU_MARKER, CPU_PY, DATA_DIR, FROZEN, GPU_MARKER, ROOT, VENV_PY

URL = os.environ.get("CRONO3D_URL", "http://127.0.0.1:8765").rstrip("/")
LOCAL = any(h in URL for h in ("127.0.0.1", "localhost"))

SPECIES = ("auto", "humanoid", "quadruped", "bird", "snake", "fish", "spider", "insect", "dragon",
           "generic", "unirig")
ANIMS = ("idle", "walk", "run", "jump", "climb", "swim", "fly", "crawl", "flex")
MESH_EXT = {".glb", ".gltf", ".obj", ".fbx", ".ply", ".stl"}

INSTRUCTIONS = """\
CRONO MODELADO 3D genera modelos 3D en la PC del usuario (como Meshy o Tripo, pero local).
Flujo normal: generate_from_image o generate_from_text -> (opcional) make_game_ready, bake_low_poly, separate_parts, remesh_model, texture_model,
upscale_texture, high_poly, rig_model -> export_model para dejar GLB/FBX/OBJ/.blend en una carpeta.
- Cada paso devuelve un job_id. Los pasos siguientes reciben ese job_id en `model` (o la ruta de un
  archivo .glb/.fbx/.obj del disco).
- Los trabajos pueden tardar minutos (en CPU, 3-10 min). Si un tool responde con status "running",
  llama a wait_job con el mismo job_id hasta que diga "done" o "error". No lo vuelvas a enviar.
- Con GPU NVIDIA usa los motores grandes (Hunyuan3D 2.1, SF3D); sin GPU usa TripoSR en CPU. crono3d_status
  dice qué hay disponible.
- Responde al usuario en español.
"""

mcp = MCPServer(name="crono3d", title="CRONO MODELADO 3D", instructions=INSTRUCTIONS, version="1.0.0")
_server_proc: subprocess.Popen | None = None


# ----------------------------------------------------------------- servidor local
def _server_cmd() -> list[str]:
    if not FROZEN:
        return [sys.executable, "-m", "server.main"]
    if VENV_PY.exists() and GPU_MARKER.exists():
        return [str(VENV_PY), "-m", "server.main"]
    if CPU_PY.exists() and CPU_MARKER.exists():
        return [str(CPU_PY), "-m", "server.main"]
    return [sys.executable, "--server"]  # el propio exe, servidor en modo simulado


async def _health(client: httpx.AsyncClient) -> dict:
    r = await client.get(f"{URL}/health", timeout=5)
    r.raise_for_status()
    return r.json()


async def _ensure_server(client: httpx.AsyncClient) -> dict:
    global _server_proc
    try:
        return await _health(client)
    except Exception:  # noqa: BLE001
        if not LOCAL:
            raise RuntimeError(f"No responde el servidor de CRONO MODELADO 3D en {URL}.") from None
    if _server_proc is None or _server_proc.poll() is not None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        log = (DATA_DIR / "server.log").open("a", encoding="utf-8")
        # Proceso aparte (fuera del grupo de Claude): si Claude cierra el MCP, el trabajo en curso
        # termina igual y la app de escritorio puede seguir usando ese servidor.
        base = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        for flags in ((base | 0x01000000, base) if os.name == "nt" else (0,)):  # 0x01000000 = BREAKAWAY_FROM_JOB
            try:
                _server_proc = subprocess.Popen(_server_cmd(), cwd=str(ROOT), stdin=subprocess.DEVNULL,
                                                stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
                break
            except OSError:
                continue
    deadline = time.time() + 90
    while time.time() < deadline:
        await asyncio.sleep(1)
        try:
            return await _health(client)
        except Exception:  # noqa: BLE001
            if _server_proc.poll() is not None:
                break
    tail = ""
    try:
        tail = "\n".join((DATA_DIR / "server.log").read_text(encoding="utf-8", errors="replace").splitlines()[-15:])
    except OSError:
        pass
    raise RuntimeError("No pude arrancar el servidor local de CRONO MODELADO 3D.\n" + tail)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(60, connect=5))


# ----------------------------------------------------------------- trabajos
def _job_view(job: dict) -> dict:
    """Lo que ve Claude de un trabajo: estado, archivos con ruta local y estadísticas."""
    jobs_dir = DATA_DIR / "jobs"
    files = {}
    for name, rel in (job.get("outputs") or {}).items():
        entry = {"url": f"{URL}/files/{rel}"}
        if LOCAL and (jobs_dir / rel).exists():
            entry["path"] = str((jobs_dir / rel).resolve())
        files[name] = entry
    params = job.get("params") or {}
    view = {
        "job_id": job["id"], "kind": job["kind"], "status": job["status"],
        "progress": round(float(job.get("progress") or 0), 2), "message": job.get("message", ""),
        "files": files,
    }
    if job.get("error"):
        view["error"] = job["error"]
    if params.get("_stats"):
        view["stats"] = params["_stats"]
    if job["status"] == "done" and "mesh" in files:
        view["viewer"] = f"{URL}/viewer/?model={files['mesh']['url']}"
        view["next"] = "Pasa este job_id en `model` para remesh, textura, rig o export."
    elif job["status"] in ("queued", "running"):
        view["next"] = f"Sigue en marcha: llama wait_job(job_id='{job['id']}')."
    return view


async def _wait(client: httpx.AsyncClient, job_id: str, seconds: float, ctx: Context | None) -> dict:
    deadline = time.time() + max(0.0, seconds)
    last = None
    misses = 0
    job = None
    while True:
        try:
            r = await client.get(f"{URL}/jobs/{job_id}", timeout=20)
        except httpx.TransportError:
            # En CPU el horneado de textura puede dejar al servidor sin responder un rato.
            misses += 1
            if _server_proc is not None and _server_proc.poll() is not None:
                raise RuntimeError("El servidor local de CRONO MODELADO 3D se cerró durante el trabajo. "
                                   "Mira data/server.log.") from None
            if time.time() >= deadline:
                view = _job_view(job) if job else {"job_id": job_id, "status": "running", "files": {}}
                view["message"] = "El servidor está ocupado (normal en CPU). Sigue en marcha."
                view["next"] = f"Llama wait_job(job_id='{job_id}') en un momento."
                return view
            await asyncio.sleep(2)
            continue
        if r.status_code == 404:
            raise ValueError(f"No existe el trabajo {job_id}")
        r.raise_for_status()
        job = r.json()
        key = (job["status"], job.get("progress"), job.get("message"))
        if ctx is not None and key != last:
            last = key
            try:
                await ctx.report_progress(float(job.get("progress") or 0), 1.0, job.get("message") or None)
            except Exception:  # noqa: BLE001
                pass
        if job["status"] in ("done", "error") or time.time() >= deadline:
            return _job_view(job)
        await asyncio.sleep(2)


def _model_source(model: str) -> tuple[dict, list[Path]]:
    """`model` es un job_id (o job_id/salida) o la ruta de un archivo 3D del disco."""
    model = (model or "").strip().strip('"')
    if not model:
        raise ValueError("Falta `model`: un job_id o la ruta de un .glb/.fbx/.obj.")
    p = Path(model).expanduser()
    if p.suffix.lower() in MESH_EXT or p.is_file():
        if not p.is_file():
            raise FileNotFoundError(f"No existe el archivo {p}")
        return {}, [p]
    return {"source": model}, []


async def _submit(kind: str, params: dict, files: list[Path], wait_seconds: float,
                  ctx: Context | None) -> dict:
    async with _client() as client:
        await _ensure_server(client)
        handles = [("files", (p.name, p.open("rb"))) for p in files]
        try:
            r = await client.post(f"{URL}/jobs", data={"kind": kind, "params": json.dumps(params)},
                                  files=handles or None)
        finally:
            for _, (_, fh) in handles:
                fh.close()
        if r.status_code >= 400:
            raise RuntimeError(f"El servidor rechazó el trabajo: {r.text}")
        return await _wait(client, r.json()["id"], wait_seconds, ctx)


WAIT_DOC = ("wait_seconds: cuánto esperar el resultado antes de responder (máx. 600). Si se acaba, "
            "devuelve status 'running' y sigues con wait_job.")


def _clamp_wait(s: float) -> float:
    return max(0.0, min(float(s), 600.0))


def tool(waits: bool = True):
    """Registra el tool; a los que esperan un trabajo les añade la nota de wait_seconds."""
    def deco(fn):
        if waits:
            fn.__doc__ = (fn.__doc__ or "").rstrip() + "\n\n" + WAIT_DOC
        return mcp.tool()(fn)
    return deco


# ----------------------------------------------------------------- tools
@tool(waits=False)
async def crono3d_status() -> dict:
    """Estado de CRONO MODELADO 3D: GPU, motor de IA (GPU/CPU/simulado), Blender y tipos de trabajo.
    Arranca el servidor local si hace falta."""
    async with _client() as client:
        h = await _ensure_server(client)
    eff = h.get("effective")
    h["resumen"] = {
        "gpu": "IA en GPU (rápida)", "cpu": "IA en CPU (lenta, TripoSR / SD-Turbo)",
        "mock": "Modo simulado: no hay motor de IA instalado, los modelos son de prueba",
    }.get(eff, eff)
    h["server"] = URL
    return h


@tool()
async def generate_from_image(image_path: str, engine: str = "auto", texture: bool = True,
                              seed: int = 1234, steps: int = 30, octree_resolution: int = 0,
                              left_image: str = "", back_image: str = "", right_image: str = "",
                              variation: int = 0, wait_seconds: float = 120, ctx: Context | None = None) -> dict:
    """Imagen a 3D: crea un modelo con textura desde una foto o dibujo del disco (png/jpg/webp).

    engine: "auto" (GPU si hay; si no, CPU), "hunyuan21" (GPU, más calidad), "hunyuan2mini" (GPU,
    más ligero), "hunyuan2mv" (GPU, varias vistas), "sf3d" (GPU, rápido), "triposr" (CPU, sin GPU).
    texture: pintar textura.
    octree_resolution: densidad de la malla (192/256/384, y 512 con 24 GB de VRAM); 0 = la que
    recomienda el perfil de la tarjeta (ver estado del servidor, campo "profile").
    left_image / back_image / right_image (opcionales): fotos del mismo objeto desde su lado izquierdo
    (su izquierda), su espalda y su lado derecho, misma pose y distancia. Mejoran mucho la forma por
    detrás y los lados: en GPU con Hunyuan3D 2mv (si está descargado), en CPU recortando TripoSR
    con las siluetas y pintando cada lado con su foto.
    variation: 0, 1, 2… para otra versión de la misma imagen (en GPU sube la semilla; en CPU cambia el
    encuadre y el umbral de TripoSR, que no usa semilla). Lanza varias y elige la mejor. """
    p = Path(image_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"No existe la imagen {p}")
    params = {"engine": engine, "texture": texture, "seed": seed + int(variation), "steps": steps,
              "octree_resolution": octree_resolution, "variation": int(variation)}
    files, order = [p], ["front"]
    for view, path in (("left", left_image), ("back", back_image), ("right", right_image)):
        if path:
            q = Path(path).expanduser()
            if not q.is_file():
                raise FileNotFoundError(f"No existe la imagen {q}")
            files.append(q)
            order.append(view)
    if len(order) > 1:
        params["view_order"] = order
    return await _submit("image_to_3d", params, files, _clamp_wait(wait_seconds), ctx)


@tool()
async def generate_from_text(prompt: str, engine: str = "auto", shape_engine: str = "auto",
                             texture: bool = True, seed: int = 1234, t_pose: bool = False,
                             wait_seconds: float = 120, ctx: Context | None = None) -> dict:
    """Texto a 3D: crea una imagen de concepto desde la descripción y luego el modelo.

    prompt: en inglés da mejores resultados (ej. "a wooden treasure chest, game asset, white background").
    engine: "auto", "triposr" (todo en CPU con SD-Turbo). shape_engine: motor de la malla en GPU
    ("auto", "hunyuan21", "hunyuan2mini", "sf3d").
    t_pose: personaje de cuerpo entero en pose T (para riggear o hacer un avatar VTuber). """
    if not prompt.strip():
        raise ValueError("Escribe una descripción.")
    params = {"prompt": prompt, "engine": engine, "shape_engine": shape_engine, "texture": texture, "seed": seed,
              "t_pose": t_pose}
    return await _submit("text_to_3d", params, [], _clamp_wait(wait_seconds), ctx)


@tool()
async def import_model(path: str, wait_seconds: float = 60, ctx: Context | None = None) -> dict:
    """Importa un modelo del disco (.glb .gltf .obj .fbx .ply .stl) para usarlo en los otros pasos."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"No existe {p}")
    return await _submit("import", {}, [p], _clamp_wait(wait_seconds), ctx)


@tool()
async def texture_model(model: str, image_path: str, engine: str = "auto", wait_seconds: float = 120,
                        ctx: Context | None = None) -> dict:
    """Pinta la textura de un modelo usando una imagen de referencia. model: job_id o ruta de archivo.
    """
    params, files = _model_source(model)
    img = Path(image_path).expanduser()
    if not img.is_file():
        raise FileNotFoundError(f"No existe la imagen {img}")
    params["engine"] = engine
    return await _submit("texture", params, files + [img], _clamp_wait(wait_seconds), ctx)


@tool()
async def upscale_texture(model: str, resolution: int = 4096, normal: bool = True, roughness: bool = True,
                          normal_strength: float = 1.0, metallic: float = 0.0, engine: str = "auto",
                          wait_seconds: float = 120, ctx: Context | None = None) -> dict:
    """Sube la textura a 4K/8K (resolution 4096 u 8192) y crea mapas PBR (normal, roughness, ORM).
    model: job_id o ruta de archivo. """
    params, files = _model_source(model)
    params.update(resolution=int(resolution), normal=normal, roughness=roughness,
                  normal_strength=float(normal_strength), metallic=float(metallic), engine=engine)
    return await _submit("texture_upscale", params, files, _clamp_wait(wait_seconds), ctx)


@tool()
async def remesh_model(model: str, mode: str = "decimate", target_faces: int = 10000, symmetry: bool = False,
                       wait_seconds: float = 120, ctx: Context | None = None) -> dict:
    """Optimiza la malla para el juego. mode: "decimate" (baja triángulos y conserva textura) o
    "quad" (retopología a quads con Blender). target_faces: caras objetivo. """
    if mode not in ("decimate", "quad"):
        raise ValueError("mode debe ser 'decimate' o 'quad'")
    params, files = _model_source(model)
    params.update(mode=mode, target_faces=int(target_faces), symmetry=symmetry)
    return await _submit("remesh", params, files, _clamp_wait(wait_seconds), ctx)


@tool()
async def make_game_ready(model: str, name: str = "Modelo", clean: bool = True, symmetry: str = "",
                          open_height: float = 0.0, open_auto: bool = False, wall_thickness: float = 0.02, height_m: float = 0.0,
                          lods: int = 3, wait_seconds: float = 120, ctx: Context | None = None) -> dict:
    """Deja el modelo listo para el motor en un paso (Blender, sin GPU), conservando la textura.

    clean: une vértices, rellena huecos y arregla normales. symmetry: "" | "+x" | "-x" (copia ese lado
    sobre el otro). open_height: 0 = no; 0.5–0.99 = corta por arriba a esa fracción de la altura y
    vacía el objeto (botes, tazas, macetas: la IA siempre los cierra). open_auto: True = busca la tapa
    que inventó la IA y corta justo debajo siguiendo su inclinación (recomendado). wall_thickness: grosor de pared
    en fracción del tamaño. height_m: escala a ese alto real en metros (0 = igual). Pivote en la base.
    lods: 0–3 copias reducidas (50 %, 25 %, 12 %); salen como lod1..lod3 y juntas en un FBX _LOD0.._LODn.
    """
    if symmetry not in ("", "+x", "-x"):
        raise ValueError("symmetry debe ser '', '+x' o '-x'")
    params, files = _model_source(model)
    params.update(name=name, clean=clean, fill_holes=clean, symmetry=symmetry, open_height=float(open_height),
                  open_auto=bool(open_auto), wall_thickness=float(wall_thickness), height_m=float(height_m), lods=int(lods))
    return await _submit("gameready", params, files, _clamp_wait(wait_seconds), ctx)


@tool()
async def bake_low_poly(model: str, target_faces: int = 10000, quads: bool = False, resolution: int = 2048,
                        maps: list[str] | None = None, name: str = "Modelo", wait_seconds: float = 120,
                        ctx: Context | None = None) -> dict:
    """Crea un low poly para el juego y le hornea texturas PBR desde el modelo actual (Cycles: GPU si
    hay, si no CPU). maps: cualquiera de "basecolor", "normal", "ao", "roughness", "metallic" (todas
    por defecto). quads: rehacer en quads con QuadriFlow en vez de reducir. resolution: 1024/2048/4096 (8192 con 16 GB de VRAM o más).
    Devuelve el GLB, un FBX y los PNG (T_BaseColor_2k.png…; export_model les antepone el nombre)."""
    params, files = _model_source(model)
    params.update(target_faces=int(target_faces), quads=bool(quads), resolution=int(resolution),
                  name=name, maps=maps or ["basecolor", "normal", "ao", "roughness", "metallic"])
    return await _submit("bake", params, files, _clamp_wait(wait_seconds), ctx)


@tool()
async def separate_parts(model: str, mode: str = "shape", parts: int = 0, remove: list[str] | None = None,
                         cap: bool = True, wait_seconds: float = 120, ctx: Context | None = None) -> dict:
    """Separa el modelo en piezas.

    mode "shape": corta por los pliegues (tapa, cuerpo, asas, ruedas…), sin IA. parts: 0 = automático
    o el número de piezas; remove: números de pieza a quitar (1 = la más grande).
    mode "character": personaje por partes con nombre: cabeza, pelo, casco, gafas, torso, brazo_izq/der,
    mano_izq/der, pierna_izq/der, pie_izq/der, falda, mochila, otros (armas, capa). remove: esas claves
    (ej. ["casco", "mochila"]); cap: tapar el borde de cada corte. Necesita los modelos «Partes de
    personaje» de Requisitos; corre en CPU o GPU.
    Devuelve parts.glb (una pieza por nodo, con textura), cada pieza suelta y parts_preview.glb (colores)."""
    params, files = _model_source(model)
    if mode == "character":
        params.update(mode="character", remove=[str(x) for x in (remove or [])], cap=bool(cap))
    else:
        params.update(mode="shape", parts=int(parts), remove=[int(x) for x in (remove or []) if str(x).isdigit()])
    return await _submit("parts", params, files, _clamp_wait(wait_seconds), ctx)


@tool()
async def high_poly(model: str, mode: str = "detail", target_faces: str = "x16", smooth: float = 0.3,
                    detail: float = 1.0, bake: bool = True, bake_resolution: int = 2048,
                    wait_seconds: float = 120, ctx: Context | None = None) -> dict:
    """Sube un low poly a high poly. mode: "detail" (subdividir y detallar, funciona sin GPU) o
    "ai" (regenerar con IA, necesita GPU). target_faces: "x4", "x16", "200k", "500k", "1m".
    bake: hornear normal map del high poly al low poly. """
    params, files = _model_source(model)
    params.update(mode=mode, target_faces=target_faces, smooth=float(smooth), detail=float(detail),
                  bake=bake, bake_resolution=int(bake_resolution))
    return await _submit("upres", params, files, _clamp_wait(wait_seconds), ctx)


@tool()
async def rig_model(model: str, species: str = "auto", animations: list[str] | None = None, flip: bool = False,
                    target: str = "ue5", wait_seconds: float = 180, ctx: Context | None = None) -> dict:
    """Pone esqueleto (y animaciones de prueba) a un modelo. Necesita Blender (la app lo descarga).

    species: "auto" (detecta la criatura), "humanoid", "quadruped", "bird", "snake", "fish", "spider",
    "insect", "dragon", "generic", o "unirig" (IA, sólo con GPU).
    animations: lista de "idle", "walk", "run", "jump", "climb", "swim", "fly", "crawl", "flex";
    las que no apliquen a la criatura se omiten. flip: invertir cabeza/cola si quedó al revés.
    target: "ue5" o "unity". """
    if species not in SPECIES:
        raise ValueError(f"species debe ser uno de {', '.join(SPECIES)}")
    bad = [a for a in (animations or []) if a not in ANIMS]
    if bad:
        raise ValueError(f"Animaciones desconocidas: {bad}. Válidas: {', '.join(ANIMS)}")
    params, files = _model_source(model)
    params.update(target=target, method="unirig" if species == "unirig" else "template",
                  species=None if species == "unirig" else species, flip=flip, animations=list(animations or []))
    return await _submit("rig", params, files, _clamp_wait(wait_seconds), ctx)


@tool()
async def export_model(model: str, dest_dir: str, name: str = "modelo",
                       formats: list[str] | None = None, target: str = "ue5",
                       wait_seconds: float = 180, ctx: Context | None = None) -> dict:
    """Exporta un modelo y copia los archivos a dest_dir (carpeta del disco; se crea si no existe).

    formats: lista de "glb", "obj", "fbx", "blend", "ue5" (por defecto glb, obj y fbx).
    target: "ue5" o "unity" (escala y ejes del FBX). """
    params, files = _model_source(model)
    fmts = [f for f in (formats or ["glb", "obj", "fbx"]) if f in ("glb", "obj", "fbx", "blend", "ue5")]
    if not fmts:
        raise ValueError("formats debe incluir glb, obj, fbx, blend o ue5")
    clean = "".join(ch for ch in name if ch.isalnum() or ch in "-_") or "modelo"
    params.update(formats=fmts, target=target, name=clean)
    view = await _submit("export", params, files, _clamp_wait(wait_seconds), ctx)
    if view["status"] == "done":
        view["saved"] = await _download(view, Path(dest_dir).expanduser())
    else:
        view["next"] = (f"Cuando termine, llama save_job_files(job_id='{view['job_id']}', "
                        f"dest_dir='{dest_dir}').")
    return view


async def _download(view: dict, dest: Path) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    saved = []
    async with _client() as client:
        for entry in view["files"].values():
            url = entry["url"]
            rel = url.split("/files/", 1)[1]
            # Mantener subcarpetas del trabajo (obj/, textures/, ue5/) sin el id del trabajo.
            parts = rel.split("/")[1:]
            out = dest.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            r = await client.get(url)
            r.raise_for_status()
            out.write_bytes(r.content)
            saved.append(str(out.resolve()))
    return saved


@tool(waits=False)
async def save_job_files(job_id: str, dest_dir: str) -> dict:
    """Copia todos los archivos de un trabajo terminado a una carpeta del disco."""
    async with _client() as client:
        await _ensure_server(client)
        view = await _wait(client, job_id, 0, None)
    if view["status"] != "done":
        raise RuntimeError(f"El trabajo {job_id} está en '{view['status']}', todavía no hay archivos.")
    view["saved"] = await _download(view, Path(dest_dir).expanduser())
    return view


@tool(waits=False)
async def wait_job(job_id: str, wait_seconds: float = 120, ctx: Context | None = None) -> dict:
    """Espera a que un trabajo termine (o hasta wait_seconds, máx. 600) y devuelve su estado y archivos."""
    async with _client() as client:
        await _ensure_server(client)
        return await _wait(client, job_id, _clamp_wait(wait_seconds), ctx)


@tool(waits=False)
async def list_jobs(limit: int = 20) -> list[dict]:
    """Últimos trabajos de la app (los más nuevos primero), con estado y archivos."""
    async with _client() as client:
        await _ensure_server(client)
        r = await client.get(f"{URL}/jobs", params={"limit": max(1, min(int(limit), 200))})
        r.raise_for_status()
        return [_job_view(j) for j in r.json()]


def main() -> None:
    import logging

    logging.getLogger("httpx").setLevel(logging.WARNING)  # sin una línea por cada consulta de estado
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
