"""Registro de trabajos: cada función recibe (ctx, params).

Parámetros comunes:
  input   -> nombre de archivo subido dentro de la carpeta del trabajo
  source  -> "<job_id>/<salida>" para encadenar con el resultado de otro trabajo
  engine  -> "auto" | "mock" | motor concreto
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import trimesh

from .. import blender_ops, config, profiles
from ..gpu import gpu_info
from ..meshio_utils import load_mesh, save_glb, stats
from . import mock


# ---------------------------------------------------------------- helpers
def use_cpu_ai(engine: str, need_text: bool = False) -> bool:
    """IA real sin GPU (TripoSR / SD-Turbo en CPU). Lento, pero sirve para probar en una laptop.

    "auto" sólo la usa si los pesos ya están descargados; "triposr" la fuerza (descarga si falta).
    """
    if engine == "mock" or config.BACKEND_MODE == "mock":
        return False
    from . import cpu_models as cm

    if not cm.available():
        if engine == "triposr":
            raise RuntimeError("Falta el motor CPU. Instálalo en Requisitos («Motor de IA sin GPU»).")
        return False
    if engine == "triposr":
        return True
    return engine == "auto" and cm.weights_ready() and (not need_text or cm.turbo_ready())


def use_gpu(engine: str) -> bool:
    if engine == "mock" or config.BACKEND_MODE == "mock":
        return False
    has_cuda = gpu_info().get("cuda", False)
    if config.BACKEND_MODE == "gpu" and not has_cuda:
        raise RuntimeError("CRONO3D_BACKEND=gpu pero no hay CUDA disponible")
    return has_cuda


def resolve_input(ctx, params: dict, key: str = "input", source_key: str = "source",
                  required: bool = True) -> Path | None:
    if params.get(key):
        p = ctx.dir / params[key]
        if not p.exists():
            raise FileNotFoundError(f"No existe el archivo subido {params[key]}")
        return p
    if params.get(source_key):
        job_id, _, out_name = str(params[source_key]).partition("/")
        meta = config.JOBS_DIR / job_id / "job.json"
        if not meta.exists():
            raise FileNotFoundError(f"No existe el trabajo {job_id}")
        import json

        outputs = json.loads(meta.read_text(encoding="utf-8")).get("outputs", {})
        rel = outputs.get(out_name or "mesh") or outputs.get("mesh")
        if not rel:
            raise FileNotFoundError(f"El trabajo {job_id} no tiene la salida '{out_name}'")
        return config.JOBS_DIR / rel
    if required:
        raise ValueError(f"Falta '{key}' o '{source_key}'")
    return None


def finish_mesh(ctx, path: Path, name: str = "mesh") -> None:
    ctx.add_output(name, path)
    try:
        ctx.job.params.setdefault("_stats", {})[name] = stats(load_mesh(path))
    except Exception:
        pass


# ------------------------------------------------------------- imagen→3D
def _view_paths(ctx, params: dict, front: Path) -> dict:
    """Vistas extra subidas con la de frente (frente, izquierda, atrás, derecha)."""
    views = {"front": front}
    for k, name in (params.get("views") or {}).items():
        if k in ("left", "back", "right") and name:
            p = ctx.dir / name
            if not p.exists():
                raise FileNotFoundError(f"No existe la vista subida {name}")
            views[k] = p
    return views


def _clean_views(ctx, views: dict, remove_background) -> dict:
    from .multiview import VIEW_LABEL

    clean = {}
    for i, (k, p) in enumerate(views.items()):
        ctx.progress(0.03 + 0.02 * i, f"Quitando fondo: vista {VIEW_LABEL[k]}")
        name = "input_rgba.png" if k == "front" else f"view_{k}_rgba.png"
        clean[k] = remove_background(p, ctx.dir / name)
        ctx.add_output("image" if k == "front" else f"view_{k}", clean[k])
    return clean


def image_to_3d(ctx, params: dict) -> None:
    image = resolve_input(ctx, params, source_key="source_image")
    engine = params.get("engine", "auto")
    out = ctx.dir / "model.glb"
    views = _view_paths(ctx, params, image)
    multi = len(views) > 1

    if engine != "triposr" and not use_gpu(engine) and use_cpu_ai(engine):
        engine = "triposr"
    if engine == "triposr" and use_cpu_ai(engine) and multi:
        from . import cpu_models as cm

        clean = _clean_views(ctx, views, cm.remove_background)
        ctx.progress(0.15, "Cargando TripoSR en CPU (la primera vez tarda más)")
        res = int(params.get("cpu_resolution") or params.get("octree_resolution") or 256)
        summary = cm.triposr_multiview(clean, out, grid_res=max(96, min(224, res * 5 // 8)),
                                       texture_size=int(params.get("texture_resolution", 1024)),
                                       progress=ctx.progress)
        ctx.job.params["_multiview"] = summary
        finish_mesh(ctx, out)
        ctx.progress(1.0, f"Listo (CPU, TripoSR + {len(clean)} vistas)")
        return
    if engine == "triposr" and use_cpu_ai(engine):
        from . import cpu_models as cm

        ctx.progress(0.05, "Quitando fondo (CPU)")
        clean = cm.remove_background(image, ctx.dir / "input_rgba.png")
        ctx.add_output("image", clean)
        ctx.progress(0.15, "Cargando TripoSR en CPU (la primera vez tarda más)")
        cm.triposr(clean, out, resolution=int(params.get("cpu_resolution") or params.get("octree_resolution") or 256),
                   texture_size=int(params.get("texture_resolution", 1024)), progress=ctx.progress,
                   variation=int(params.get("variation", 0)))
        finish_mesh(ctx, out)
        ctx.progress(1.0, "Listo (CPU, TripoSR" + (f", variación {params['variation']})" if params.get("variation") else ")"))
        return

    if not use_gpu(engine):
        ctx.progress(0.2, "Modo simulado: generando relieve desde la silueta (sin IA)")
        save_glb(mock.image_relief(image), out)
        finish_mesh(ctx, out)
        ctx.progress(1.0, "Listo (simulado" + (", sólo la vista de frente)" if multi else ")"))
        return

    from . import gpu_models as gm

    note = ""
    if multi and engine in ("auto", "hunyuan21", "hunyuan2mini", "hunyuan2mv"):
        if gm.mv_ready():
            clean_views = _clean_views(ctx, views, gm.remove_background)
            clean = clean_views["front"]
            ctx.progress(0.15, f"Generando forma con Hunyuan3D 2mv ({len(clean_views)} vistas)")
            shape = gm.hunyuan_shape_mv(
                clean_views, ctx.dir / "shape.glb", steps=int(params.get("steps", 30)),
                octree_resolution=int(params.get("octree_resolution") or profiles.get("octree_default")), seed=int(params.get("seed", 1234)),
            )
            finish_mesh(ctx, shape, "shape")
            if params.get("texture", True):
                ctx.progress(0.6, "Texturizando con la vista de frente (Hunyuan3D paint)")
                gm.hunyuan_paint(shape, clean, out)
            else:
                shutil.copy(shape, out)
            finish_mesh(ctx, out)
            ctx.progress(1.0, f"Listo (Hunyuan3D 2mv, {len(clean_views)} vistas)")
            return
        note = " · sólo se usó el frente: descarga «Hunyuan3D 2mv» en Requisitos para usar las demás vistas"
        if engine == "hunyuan2mv":
            engine = "auto"
    elif engine == "hunyuan2mv":
        engine = "auto"  # 2mv con una sola foto: mejor el modelo normal

    ctx.progress(0.05, "Quitando fondo")
    clean = gm.remove_background(image, ctx.dir / "input_rgba.png")
    ctx.add_output("image", clean)

    if engine in ("auto", "hunyuan21", "hunyuan2mini"):
        variant = "2mini" if engine == "hunyuan2mini" else "2.1"
        ctx.progress(0.15, f"Generando forma con Hunyuan3D {variant}")
        shape = gm.hunyuan_shape(
            clean, ctx.dir / "shape.glb", variant=variant,
            steps=int(params.get("steps", 30)),
            octree_resolution=int(params.get("octree_resolution") or profiles.get("octree_default")),
            seed=int(params.get("seed", 1234)),
        )
        finish_mesh(ctx, shape, "shape")
        if params.get("texture", True):
            ctx.progress(0.6, "Texturizando (Hunyuan3D paint, con descarga a RAM)")
            gm.hunyuan_paint(shape, clean, out)
        else:
            shutil.copy(shape, out)
    elif engine == "sf3d":
        ctx.progress(0.2, "Generando con Stable Fast 3D")
        gm.sf3d(clean, out, int(params.get("texture_resolution", 1024)))
    else:
        raise ValueError(f"Motor desconocido: {engine}")

    finish_mesh(ctx, out)
    ctx.progress(1.0, "Listo" + note)


# --------------------------------------------------------------- texto→3D
# Personaje listo para riggear: cuerpo completo, brazos estirados, de frente.
T_POSE_PROMPT = (", full body character standing in a T-pose, arms stretched straight out to the sides, "
                 "legs straight and slightly apart, facing the camera, symmetrical, hands open")


def text_to_3d(ctx, params: dict) -> None:
    prompt = (params.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Escribe una descripción")
    if params.get("t_pose"):
        prompt += T_POSE_PROMPT
    engine = params.get("engine", "auto")

    cpu_engine = engine if engine == "triposr" else params.get("shape_engine", "auto")
    if not use_gpu(engine) and (engine == "triposr" or use_cpu_ai(cpu_engine, need_text=True)):
        from . import cpu_models as cm

        if engine == "triposr" and not cm.available():
            use_cpu_ai("triposr")  # lanza el error claro
        ctx.progress(0.03, "Generando imagen de referencia (SD-Turbo en CPU)")
        img = cm.text_to_image(prompt, ctx.dir / "concept.png", seed=int(params.get("seed", 1234)))
        ctx.add_output("concept", img)
        cm.unload_all()
        image_to_3d(ctx, {**params, "input": img.name, "engine": "triposr"})
        return

    if not use_gpu(engine):
        ctx.progress(0.3, "Modo simulado: primitiva según palabras clave (sin IA)")
        out = save_glb(mock.text_primitive(prompt), ctx.dir / "model.glb")
        finish_mesh(ctx, out)
        ctx.progress(1.0, "Listo (simulado)")
        return

    from . import gpu_models as gm

    ctx.progress(0.05, "Generando imagen de referencia (SDXL-Turbo)")
    img = gm.text_to_image(prompt, ctx.dir / "concept.png", seed=int(params.get("seed", 1234)))
    ctx.add_output("image", img)
    gm.unload_all()
    params = {**params, "input": img.name, "engine": params.get("shape_engine", "auto")}
    image_to_3d(ctx, params)


# ---------------------------------------------------------------- textura
def texture(ctx, params: dict) -> None:
    """Pinta el modelo desde una imagen, o desde un texto (params["prompt"]) si no hay imagen."""
    mesh_path = resolve_input(ctx, params)
    gpu = use_gpu(params.get("engine", "auto"))
    prompt = str(params.get("prompt") or "").strip()
    from_text = bool(prompt and not params.get("image") and not params.get("source_image"))
    if from_text:
        from . import text_texture as TT

        if not gpu:
            from . import cpu_models as cm

            if not cm.turbo_ready():
                raise RuntimeError("Para texturizar con texto sin GPU descarga «SD-Turbo — texto a imagen en CPU» "
                                   "en Requisitos.")
        ctx.progress(0.05, "Dibujando el modelo de frente y pintándolo según tu texto")
        image = TT.reference(mesh_path, prompt, ctx.dir / "ref_texto.png", gpu, seed=int(params.get("seed", 1234)),
                             strength=float(params.get("strength") or 0.7), source=params.get("source"),
                             side=str(params.get("side") or "auto"))
        ctx.add_output("reference", image)
    else:
        image = resolve_input(ctx, params, key="image", source_key="source_image")
    out = ctx.dir / "textured.glb"
    if not gpu and from_text:
        ctx.progress(0.8, "Sin GPU: pegando la imagen sobre el modelo desde el frente")
        az = json.loads((ctx.dir / "vista.json").read_text(encoding="utf-8"))["az"]
        save_glb(TT.project(load_mesh(mesh_path), image, az), out)
    elif not gpu:
        ctx.progress(0.3, "Sin GPU: proyección frontal de la imagen")
        save_glb(mock.fake_texture(load_mesh(mesh_path), image), out)
    else:
        from . import gpu_models as gm

        ctx.progress(0.1, "Quitando fondo")
        clean = gm.remove_background(image, ctx.dir / "ref_rgba.png")
        ctx.progress(0.2, "Texturizando con Hunyuan3D paint")
        gm.hunyuan_paint(mesh_path, clean, out)
    finish_mesh(ctx, out)
    ctx.progress(1.0, "Listo")


# ----------------------------------------------------------------- remesh
def remesh(ctx, params: dict) -> None:
    mesh_path = resolve_input(ctx, params)
    mode = params.get("mode", "decimate")
    target = int(params.get("target_faces", 10000))
    out = ctx.dir / "remeshed.glb"

    if mode == "quad":
        ctx.progress(0.1, "Retopología a quads con QuadriFlow (Blender)")
        blender_ops.run("quad_remesh.py", {"input": str(mesh_path), "output": str(out),
                                           "target_faces": target,
                                           "symmetry": bool(params.get("symmetry", False))})
    else:
        ctx.progress(0.2, f"Reduciendo a ~{target} triángulos")
        mesh = load_mesh(mesh_path)
        if len(mesh.faces) > target:
            ratio = 1.0 - target / len(mesh.faces)
            mesh = mesh.simplify_quadric_decimation(percent=ratio)
        save_glb(mesh, out)
    finish_mesh(ctx, out)
    ctx.progress(1.0, "Listo")


# -------------------------------------------------------------- game-ready
def gameready(ctx, params: dict) -> None:
    """Limpieza, simetría, abrir/vaciar, pivote/escala y LODs en un paso (Blender, sin GPU)."""
    mesh_path = resolve_input(ctx, params)
    out = ctx.dir / "gameready.glb"
    fbx = ctx.dir / "gameready_lods.fbx"
    lods = max(0, min(3, int(params.get("lods", 3))))
    ctx.progress(0.1, "Preparando para el juego (Blender)")
    res = blender_ops.run("gameready.py", {
        "input": str(mesh_path), "output": str(out), "fbx_output": str(fbx),
        "name": str(params.get("name") or "Modelo"), "target": params.get("target", "ue5"),
        "clean": bool(params.get("clean", True)), "fill_holes": bool(params.get("fill_holes", True)),
        "symmetry": params.get("symmetry") or "", "open_height": float(params.get("open_height") or 0),
        "open_auto": bool(params.get("open_auto")),
        "wall_thickness": float(params.get("wall_thickness") or 0.02),
        "pivot_base": bool(params.get("pivot_base", True)), "height_m": float(params.get("height_m") or 0),
        "lods": lods,
    })
    finish_mesh(ctx, out)
    for i, f in enumerate(res.get("lod_files") or [], start=1):
        ctx.add_output(f"lod{i}", Path(f))
    ctx.add_output("fbx", fbx)
    ctx.job.params["_lod_triangles"] = res.get("lods")
    tri = " / ".join(f"{n:,}" for n in res.get("lods") or [])
    ctx.progress(1.0, "Listo: " + ", ".join(res.get("steps") or ["sin cambios"]) + (f" · LODs {tri} triángulos" if lods else ""))


# ------------------------------------------------------- horneado PBR
def _low_with_uv(high_path: Path, target: int, out: Path) -> bool:
    """Low poly reducido con UV de xatlas (islas grandes y limpias). False si falta xatlas."""
    try:
        import fast_simplification
        import numpy as np
        import xatlas
    except ImportError:
        return False
    m = load_mesh(high_path)
    m.merge_vertices(merge_tex=True, merge_norm=True)
    v = np.asarray(m.vertices, np.float32)
    f = np.asarray(m.faces)
    if len(f) > target:
        v, f = fast_simplification.simplify(v, f, target_reduction=1 - target / len(f))
    vm, idx, uv = xatlas.parametrize(v, f)
    trimesh.Trimesh(v[vm], idx, process=False, visual=trimesh.visual.TextureVisuals(uv=uv)).export(str(out))
    return True


def bake(ctx, params: dict) -> None:
    """Low poly para el juego con color, normal, AO, rugosidad y metálico horneados del modelo actual."""
    high = resolve_input(ctx, params)
    target = int(params.get("target_faces", 10000))
    quads = bool(params.get("quads", False))
    res = int(params.get("resolution", 2048))
    name = str(params.get("name") or "Modelo")
    out = ctx.dir / "baked_low.glb"
    fbx = ctx.dir / "baked_low.fbx"
    args = {"input": str(high), "output": str(out), "fbx_output": str(fbx), "texture_dir": str(ctx.dir / "textures"),
            "resolution": res, "name": name, "target_faces": target, "quads": quads,
            "target": params.get("target", "ue5"),
            "maps": params.get("maps") or ["basecolor", "normal", "ao", "roughness", "metallic"]}
    if not quads:
        ctx.progress(0.05, "Desplegando UV en islas limpias (xatlas)" if params.get("_uv")
                     else f"Reduciendo a ~{target:,} triángulos y desplegando UV")
        low_in = ctx.dir / "low_uv.glb"
        if _low_with_uv(high, target, low_in):
            args["low"] = str(low_in)
    ctx.progress(0.2, f"Horneando mapas PBR {res // 1024}K con Cycles (GPU si hay, si no CPU)")
    r = blender_ops.run("bake_lowpoly.py", args, timeout=3600)
    finish_mesh(ctx, out)
    ctx.add_output("fbx", fbx)
    maps = {m: Path(p) for m, p in (r.get("maps") or {}).items()}
    for m, p in maps.items():
        ctx.add_output(f"tex_{m}", p)
    if {"ao", "roughness", "metallic"} & set(maps):
        # ORM empaquetado (R=AO, G=rugosidad, B=metálico): lo que usa el material de UE5 directamente.
        from PIL import Image

        def chan(key, default):
            return Image.open(maps[key]).convert("L") if key in maps else Image.new("L", (res, res), default)

        orm = Image.merge("RGB", (chan("ao", 255), chan("roughness", 200), chan("metallic", 0)))
        op = ctx.dir / "textures" / f"T_ORM_{res // 1024}k.png"
        orm.save(op)
        ctx.add_output("tex_orm", op)
    what = "UV nuevas" if params.get("_uv") else "low poly"
    ctx.progress(1.0, f"Listo: {what} de {r.get('triangles', 0):,} triángulos con {len(r.get('maps') or {})} mapas "
                      f"{res // 1024}K (horneado en {r.get('device')})")


# ------------------------------------------------------------- partes
def _complete_parts(ctx, pieces: list, start: float = 0.55, end: float = 0.85) -> tuple[list, str]:
    """Completa la parte oculta de cada pieza. GPU: HoloPart (IA). CPU o sin el modelo: tapa los cortes.

    Devuelve las piezas nuevas y cómo se hizo (para el mensaje final)."""
    from . import character_parts as CP
    from . import part_complete as PC

    if gpu_info().get("cuda", False) and PC.ready():
        def prog(f, msg):
            ctx.progress(start + (end - start) * f, msg)

        try:
            return PC.complete(pieces, progress=prog), "completadas con IA (HoloPart)"
        except Exception as exc:  # noqa: BLE001 - sin VRAM u otro fallo: sigue con el método simple
            ctx.progress(start, f"HoloPart falló ({exc}); tapo los cortes sin IA")
    ctx.progress(start, "Cerrando cada pieza (tapar cortes, sin IA)")
    why = "cortes tapados (para reconstruir lo oculto con IA hace falta GPU y «HoloPart» en Requisitos)"
    return [CP.cap_holes(p)[0] for p in pieces], why


def separate_parts(ctx, params: dict) -> None:
    """Separa el modelo en partes (tapa, cuerpo, ruedas…) por sus pliegues. Sin IA: CPU o GPU igual.

    parts: 0 = automático, o cuántas partes. remove: números de parte a quitar (1 = la más grande).
    mode: "shape" (por pliegues, cualquier objeto) | "character" (personaje: cabeza, brazos, manos…).
    complete: reconstruir la parte oculta de cada pieza (GPU con HoloPart; CPU: tapar los cortes)."""
    if params.get("mode") == "character":
        return separate_character(ctx, params)
    from . import parts as P

    mesh_path = resolve_input(ctx, params)
    ctx.progress(0.1, "Buscando los pliegues entre piezas")
    mesh = load_mesh(mesh_path)
    labels = P.segment(mesh, parts=int(params.get("parts") or 0),
                       concavity=float(params.get("concavity") or 1.0))
    pieces = P.split(mesh, labels)
    remove = {int(x) for x in (params.get("remove") or [])}
    keep = [(i + 1, p) for i, p in enumerate(pieces) if (i + 1) not in remove]
    if not keep:
        raise ValueError("No puedes quitar todas las partes.")
    how = ""
    if params.get("complete"):
        done, how = _complete_parts(ctx, [p for _, p in keep], 0.4, 0.85)
        keep = [(n, q) for (n, _), q in zip(keep, done)]
        how = f" · {how}"
    ctx.progress(0.88, f"Guardando {len(keep)} partes")
    scene = trimesh.Scene()
    for n, p in keep:
        scene.add_geometry(p, node_name=f"Parte_{n}", geom_name=f"Parte_{n}")
        part_path = ctx.dir / f"parte_{n}.glb"
        p.export(str(part_path), file_type="glb")
        ctx.add_output(f"part_{n}", part_path)
    out = ctx.dir / "parts.glb"
    scene.export(str(out), file_type="glb")
    finish_mesh(ctx, out)
    prev = ctx.dir / "parts_preview.glb"
    P.preview([p for _, p in keep]).export(str(prev), file_type="glb")
    ctx.add_output("preview", prev)
    share = [round(100 * p.area / mesh.area) for _, p in keep]
    ctx.job.params["_parts"] = [{"n": n, "faces": len(p.faces), "area_pct": a} for (n, p), a in zip(keep, share)]
    gone = f" · quitadas: {', '.join(map(str, sorted(remove)))}" if remove else ""
    ctx.progress(1.0, f"Listo: {len(pieces)} partes ({', '.join(f'{n}: {a}%' for (n, _), a in zip(keep, share))})"
                      f"{gone}{how}")


def separate_character(ctx, params: dict) -> None:
    """Personaje por partes: cabeza, pelo, casco, gafas, torso, brazos, manos, piernas, pies, falda,
    mochila y otros. remove: claves a quitar (ej. ["casco", "mochila"]). cap: tapar los cortes."""
    from . import character_parts as CP

    mesh_path = resolve_input(ctx, params)
    mesh = load_mesh(mesh_path)
    gpu = gpu_info().get("cuda", False)
    parser = CP.Parser(use_gpu=gpu)
    try:
        pose = CP.Pose(use_gpu=gpu)
    except FileNotFoundError:
        pose = None  # sin esqueleto: brazos y manos salen de la ropa y la forma (menos fino)
    names, info = CP.segment(mesh, parser, pose=pose, progress=ctx.progress)
    ctx.progress(0.88, "Guardando las piezas")
    remove = {str(x) for x in (params.get("remove") or [])}
    complete = bool(params.get("complete"))
    pieces = [(k, n, p) for k, n, p in CP.split(mesh, names, cap=bool(params.get("cap", True)) and not complete)
              if k not in remove]
    if not pieces:
        raise ValueError("No puedes quitar todas las partes.")
    how = ""
    if complete:
        done, how = _complete_parts(ctx, [p for _, _, p in pieces], 0.6, 0.86)
        pieces = [(k, n, q) for (k, n, _), q in zip(pieces, done)]
        how = f" · {how}"
    scene = trimesh.Scene()
    for key, name, p in pieces:
        scene.add_geometry(p, node_name=name, geom_name=key)
        path = ctx.dir / f"{key}.glb"
        p.export(str(path), file_type="glb")
        ctx.add_output(f"part_{key}", path)
    out = ctx.dir / "parts.glb"
    scene.export(str(out), file_type="glb")
    finish_mesh(ctx, out)
    prev = ctx.dir / "parts_preview.glb"
    CP.preview(pieces).export(str(prev), file_type="glb")
    ctx.add_output("preview", prev)
    total = mesh.area
    area = {k: mesh.area_faces[names == k].sum() for k, _, _ in pieces}
    ctx.job.params["_parts"] = [{"key": k, "name": n, "faces": int((names == k).sum()),
                                 "area_pct": round(100 * area[k] / total, 1)} for k, n, _ in pieces]
    gone = f" · quitadas: {', '.join(sorted(remove))}" if remove else ""
    hint = "" if info.get("skeleton") else (" · sin esqueleto: descarga «Partes de personaje — esqueleto» "
                                             "en Requisitos para cortar mejor brazos y manos")
    ctx.progress(1.0, f"Listo ({info['device']}): {len(pieces)} piezas — "
                      + ", ".join(n for _, n, _ in pieces) + gone + how + hint)


# ----------------------------------------------------------------- vtuber
def vtuber(ctx, params: dict) -> None:
    """Avatar VTuber (.vrm): esqueleto humanoide en pose T, pesos, física del pelo, boca que se abre y
    expresiones (A I U E O, parpadeo, mirar, alegre, enojado, triste, divertido, sorpresa).
    height: altura en metros. title/author/commercial: datos de la licencia del VRM.
    Corre en CPU o GPU (análisis con ONNX) y Blender."""
    from .. import vrm
    from . import character_parts as CP
    from . import vtuber_prep as VT

    _missing(vtuber_requirements()["rig3d"], "crear el avatar 3D")
    mesh_path = resolve_input(ctx, params)
    mesh = load_mesh(mesh_path)
    height = float(params.get("height") or 1.6)
    gpu = gpu_info().get("cuda", False)
    work = ctx.dir / "vtuber"
    guide = VT.prepare(mesh, work, height=height, use_gpu=gpu,
                       progress=lambda f, m: ctx.progress(0.55 * f, m))
    if not guide.get("face"):
        ctx.progress(0.56, "No encontré la cara con claridad: el avatar sale sin expresiones")
    ctx.progress(0.58, "Esqueleto, pose T, pesos, pelo y expresiones (Blender)")
    rig = ctx.dir / "avatar_blender.glb"
    res = blender_ops.run("vtuber.py", {"guide": str(work / "guide.json"), "dir": str(work), "output": str(rig),
                                        "hair_chains": int(params.get("hair_chains") or 0)})
    ctx.progress(0.9, "Creando el archivo VRM")
    j = guide["joints"]
    head_len = float(np.linalg.norm(np.array(j["headTop"]) - np.array(j["head"])))
    name = "".join(ch for ch in str(params.get("title") or "avatar") if ch.isalnum() or ch in "-_ ").strip() or "avatar"
    meta = {"title": str(params.get("title") or "Avatar"), "author": str(params.get("author") or ""),
            "commercialUssageName": "Allow" if params.get("commercial", True) else "Disallow"}
    out = ctx.dir / f"{name.replace(' ', '_')}.vrm"
    info = vrm.convert(rig, out, meta=meta, hair_chains=res.get("hair_chains"), head_len=head_len)
    ctx.add_output("vrm", out)
    finish_mesh(ctx, rig)
    ctx.job.params["_vtuber"] = {"expressions": info["expressions"], "hair_chains": info["hair_chains"],
                                 "bones": info["bones"], "mouth_cut": res.get("mouth_cut", 0),
                                 "face": bool(guide.get("face"))}
    exp = len(info["expressions"])
    ctx.progress(1.0, f"Listo: {out.name} · {info['bones']} huesos humanoides · {exp} expresiones · "
                      f"{info['hair_chains']} mechones con física" + ("" if guide.get("face") else " · sin cara"))


# ----------------------------------------------------------- vtuber 2D
def vtuber_character(ctx, params: dict) -> None:
    """Crea con IA la imagen de un personaje para VTuber 2D (de frente, de pecho para arriba).
    GPU: Animagine XL 4.0 si está descargado (o SDXL-Turbo). CPU: SD-Turbo. Varias opciones con count."""
    prompt = (params.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Describe a tu personaje (pelo, ojos, ropa…)")
    count = max(1, min(4, int(params.get("count") or 1)))
    seed = int(params.get("seed", 1234))
    model = params.get("model", "auto")  # auto · animagine · sdxl · cpu
    gpu = use_gpu(params.get("engine", "auto")) and model != "cpu"
    if model in ("animagine", "sdxl") and not gpu:
        name = "Animagine XL 4.0" if model == "animagine" else "SDXL-Turbo"
        raise RuntimeError(f"{name} necesita una GPU NVIDIA y esta PC no tiene. Elige «SD-Turbo (sin GPU)» o "
                           "«Automático» en «IA para dibujar», o créalo en la PC con la RTX.")
    if gpu:
        from . import gpu_models as gm

        if model == "animagine" and not gm.anime_ready():
            raise RuntimeError("Para dibujar con Animagine XL 4.0 falta descargar en Requisitos: "
                               "«VTuber — Animagine XL 4.0»")
        if model == "sdxl" or (model == "auto" and not gm.anime_ready()):
            how = "SDXL-Turbo"
        else:
            how = "Animagine XL 4.0"
        make = lambda p, o, seed: gm.vtuber_image(p, o, seed=seed, model=model)  # noqa: E731
    else:
        from . import cpu_models as cm

        _missing(vtuber_requirements()["draw"], "dibujar el personaje sin GPU (o sube tu propia imagen)")
        how, make = "SD-Turbo en CPU", cm.vtuber_image
    for i in range(count):
        ctx.progress(0.05 + 0.9 * i / count, f"Dibujando opción {i + 1} de {count} ({how})")
        out = make(prompt, ctx.dir / f"personaje_{i + 1}.png", seed=seed + i)
        ctx.add_output(f"image_{i + 1}" if i else "image", out)
    if gpu:
        gm.unload_all()
    else:
        cm.unload_all()
    ctx.progress(1.0, f"Listo: {count} opción(es) con {how}. Elige una y pulsa «Convertir en VTuber 2D»")


def vtuber_psd(ctx, params: dict) -> None:
    """PSD por capas de un VTuber 2D ya creado (params.job = id del trabajo vtuber2d)."""
    from .vtuber_psd import export_psd

    rig = config.JOBS_DIR / str(params.get("job", "")) / "vtuber2d" / "rig.json"
    if not rig.exists():
        raise ValueError("No encuentro ese VTuber 2D. Elige uno de «Mis VTubers».")
    ctx.progress(0.3, "Creando el PSD por capas")
    ctx.add_output("psd", export_psd(rig, ctx.dir / "vtuber_capas.psd"))
    ctx.progress(1.0, "Listo: PSD por capas (face, eyewhite, irides, eyelash, eyebrow, mouth, front hair, body)")


def vtuber2d(ctx, params: dict) -> None:
    """Una imagen de frente -> modelo VTuber 2D por capas (parts/*.png + rig.json) para el visor
    vtuber2d.html. Corre en CPU o GPU (rembg, MediaPipe y LaMa con ONNX)."""
    from . import inpaint as INP
    from . import vtuber_layers as V2

    _missing(vtuber_requirements()["layers"], "convertir la imagen en VTuber 2D")
    img = resolve_input(ctx, params)
    rig = V2.build(img, ctx.dir / "vtuber2d", progress=lambda f, m: ctx.progress(0.02 + 0.95 * f, m))
    ctx.add_output("rig", ctx.dir / "vtuber2d" / "rig.json")
    ctx.add_output("preview", ctx.dir / "vtuber2d" / "preview.png")
    ctx.job.params["_vtuber2d"] = {"parts": [p["id"] for p in rig["parts"]], "lama": INP.ready(),
                                   "brows": len(rig["brows"])}
    try:  # PSD por capas con nombres estándar, para Live2D Cubism Editor o para generar el .moc3
        from .vtuber_psd import export_psd

        ctx.add_output("psd", export_psd(ctx.dir / "vtuber2d" / "rig.json", ctx.dir / "vtuber_capas.psd"))
    except ImportError:
        pass
    fill = "LaMa" if INP.ready() else "relleno básico (descarga «Relleno con IA (LaMa)» para mejor calidad)"
    ctx.progress(1.0, f"Listo: {len(rig['parts'])} capas · relleno con {fill}")


# -------------------------------------------------------- VTuber: qué falta
def vtuber_requirements() -> dict:
    """Qué hace falta para cada forma de crear un VTuber en ESTE servidor, con el nombre que tiene en
    Requisitos. Lo usa la app para explicar por qué un botón no funciona antes de pulsarlo."""
    from . import character_parts as CP
    from . import inpaint as INP
    from . import vtuber_layers as V2

    gpu = gpu_info().get("cuda", False) and config.BACKEND_MODE != "mock"
    try:
        from . import cpu_models as cm

        cpu_engine, triposr, turbo = cm.available(), cm.weights_ready(), cm.turbo_ready()
    except Exception:  # noqa: BLE001
        cpu_engine = triposr = turbo = False
    gm_ok = sdxl = anime = hy = False
    if gpu:
        from . import gpu_models as gm

        sdxl = (config.MODELS_DIR / "stabilityai" / "sdxl-turbo" / "model_index.json").exists()
        anime = gm.anime_ready()
        hy = (config.MODELS_DIR / "tencent" / "Hunyuan3D-2.1").exists()
        gm_ok = True
    try:
        import mediapipe  # noqa: F401
        mp_ok = True
    except ImportError:
        mp_ok = False
    try:
        import sounddevice  # noqa: F401
        mic_ok = True
    except ImportError:
        mic_ok = False

    def item(ok, name, why, need=True):
        return {"ok": bool(ok), "name": name, "why": why, "required": need}

    draw = ([item(sdxl or anime, "SDXL-Turbo — texto a imagen", "dibujar tu personaje con la GPU"),
             item(anime, "VTuber — Animagine XL 4.0", "dibujos anime de más calidad (opcional)", False)]
            if gm_ok else
            [item(cpu_engine, "Motor de IA sin GPU (CPU, lento)", "dibujar tu personaje sin GPU"),
             item(turbo, "SD-Turbo — texto a imagen en CPU", "dibujar tu personaje sin GPU")])
    shape = ([item(hy, "Hunyuan3D 2.1 — forma (calidad)", "crear el cuerpo 3D con la GPU")] if gm_ok else
             [item(cpu_engine, "Motor de IA sin GPU (CPU, lento)", "crear el cuerpo 3D sin GPU"),
              item(triposr, "TripoSR — imagen a 3D en CPU", "crear el cuerpo 3D sin GPU")])
    return {
        "gpu": bool(gpu),
        "layers": [item(mp_ok and V2.landmarker_path().exists(), "VTuber — puntos de la cara (MediaPipe)",
                        "encontrar ojos, cejas y boca"),
                   item(INP.ready(), "VTuber — relleno con IA (LaMa)", "rellenar lo que queda tapado (sin él, "
                        "se usa un relleno básico)", False)],
        "draw": draw,
        "rig3d": [item(CP.ready(), "Partes de personaje — análisis de cuerpo", "saber dónde está cada parte"),
                  item((config.MODELS_DIR / CP.POSE_FILE).exists(), "Partes de personaje — esqueleto (DWPose)",
                       "poner los huesos en su sitio"),
                  item(blender_ops.available(), "Blender 4.2 LTS (portable)", "armar el esqueleto y las expresiones")],
        "shape": shape,
        "live": [item(mp_ok and V2.landmarker_path().exists(), "VTuber — puntos de la cara (MediaPipe)",
                      "seguir tu cara con la cámara"),
                 item(mic_ok, "Motor de IA (vuelve a instalarlo para añadir el micrófono)",
                      "mover la boca con tu voz", False)],
    }


def _missing(items: list, what: str) -> None:
    falta = [i["name"] for i in items if i["required"] and not i["ok"]]
    if falta:
        raise RuntimeError(f"Para {what} falta descargar en Requisitos: " + " · ".join(f"«{n}»" for n in falta))


class _Part:
    """Reparte el progreso de un trabajo de varios pasos: cada paso va de a a b."""

    def __init__(self, ctx, a: float, b: float):
        self._ctx, self._a, self._b = ctx, a, b

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def progress(self, value: float, message: str = "") -> None:
        self._ctx.progress(self._a + (self._b - self._a) * max(0.0, min(1.0, value)), message)


def vtuber3d(ctx, params: dict) -> None:
    """Avatar VTuber 3D (.vrm) de principio a fin: descripción o imagen de cuerpo entero -> modelo 3D en
    pose T -> esqueleto, física del pelo y expresiones. GPU (Hunyuan3D) o CPU (TripoSR, más simple)."""
    req = vtuber_requirements()
    _missing(req["rig3d"], "crear el avatar 3D")
    prompt = (params.get("prompt") or "").strip()
    if params.get("from_mesh"):  # el modelo 3D actual (del historial o abierto del disco)
        mesh = resolve_input(ctx, params)
        if mesh.suffix.lower() in (".glb", ".vrm"):
            shutil.copy(mesh, ctx.dir / "model.glb")
        else:
            save_glb(load_mesh(mesh), ctx.dir / "model.glb")
    else:
        _missing(req["shape"], "crear el cuerpo 3D")
        if not params.get("input"):
            if not prompt:
                raise ValueError("Describe a tu personaje o sube una imagen de cuerpo entero.")
            _missing(req["draw"], "dibujar el personaje")
        step = _Part(ctx, 0.0, 0.6)
        shape = params.get("shape", "auto")  # auto · hunyuan21 · hunyuan2mini · sf3d · triposr
        if shape not in ("auto", "triposr") and not req["gpu"]:
            names = {"hunyuan21": "Hunyuan3D 2.1", "hunyuan2mini": "Hunyuan3D 2 mini", "sf3d": "Stable Fast 3D"}
            raise RuntimeError(f"{names.get(shape, shape)} necesita una GPU NVIDIA y esta PC no tiene. Elige "
                               "«TripoSR (sin GPU)» o «Automático» en «IA para el 3D», o créalo en la PC con la RTX.")
        cpu = shape == "triposr" or not req["gpu"]
        if params.get("input"):
            image_to_3d(step, {"input": params["input"], "engine": "triposr" if cpu else shape})
        else:
            text_to_3d(step, {"prompt": prompt + ", anime style vtuber", "t_pose": True,
                              "engine": "triposr" if cpu else "auto",
                              "shape_engine": shape,
                              "seed": int(params.get("seed", 1234))})
    rig = {k: v for k, v in params.items() if k in ("height", "title", "author", "commercial", "hair_chains")}
    vtuber(_Part(ctx, 0.6, 1.0), {**rig, "input": "model.glb"})


# -------------------------------------------------------------------- rig
ANIM_CLIPS = ("idle", "walk", "run", "jump", "climb", "swim", "fly", "crawl", "flex")
SPECIES = ("auto", "humanoid", "quadruped", "bird", "snake", "fish", "spider", "insect", "dragon", "generic")


def rig(ctx, params: dict) -> None:
    """method: "template" (Blender, plantillas ajustadas a la forma) | "unirig" (IA, GPU).
    species: auto | humanoid | quadruped | bird | snake | fish | spider | insect | dragon | generic.
    animations: clips de prueba (idle, walk, run, jump, climb, swim, fly, crawl, flex)."""
    mesh_path = resolve_input(ctx, params)
    method = params.get("method", "humanoid")
    target = params.get("target", "ue5")
    clips = [a for a in (params.get("animations") or []) if a in ANIM_CLIPS]
    out = ctx.dir / "rigged.glb"
    fbx = ctx.dir / "rigged.fbx"

    if method == "unirig":
        if not use_gpu(params.get("engine", "auto")):
            raise RuntimeError("UniRig necesita una GPU NVIDIA con CUDA. En esta PC usa las plantillas (Automático, Cuadrúpedo, Ave…).")
        from . import gpu_models as gm
        from . import unirig

        gm.unload_all(force=True)  # UniRig corre en otro proceso y necesita la VRAM libre
        raw = ctx.dir / "unirig_raw.glb"
        unirig.rig(ctx, mesh_path, raw, seed=int(params.get("seed", 12345)))
        if blender_ops.available():
            ctx.progress(0.9, "Añadiendo animaciones de prueba y FBX (Blender)" if clips else "Creando FBX (Blender)")
            res = blender_ops.run("animate.py", {"input": str(raw), "output": str(out), "fbx_output": str(fbx),
                                                 "target": target, "animations": clips or ["flex"]})
            ctx.add_output("fbx", fbx)
            msg = f"Listo: {res.get('bones')} huesos (UniRig), clips: {', '.join(res.get('clips') or []) or 'ninguno'}"
        else:
            shutil.copy(raw, out)
            msg = "Listo (UniRig). Instala Blender para el FBX y las animaciones de prueba"
        finish_mesh(ctx, out)
        ctx.progress(1.0, msg)
        return

    species = params.get("species") or ("humanoid" if method == "humanoid" else "auto")
    if species not in SPECIES:
        raise ValueError(f"Tipo de esqueleto desconocido: {species}")
    what = "detectando el tipo de criatura" if species == "auto" else "ajustando la plantilla"
    ctx.progress(0.1, f"Creando esqueleto ({what}), pesos y {len(clips)} animaciones (Blender)")
    res = blender_ops.run("rig_creature.py", {
        "input": str(mesh_path), "output": str(out), "fbx_output": str(fbx), "target": target,
        "species": species, "flip": bool(params.get("flip")), "animations": clips,
    })
    ctx.job.params["_species"] = res.get("species")
    finish_mesh(ctx, out)
    ctx.add_output("fbx", fbx)
    extra = f", clips: {', '.join(res['clips'])}" if res.get("clips") else ""
    ctx.progress(1.0, f"Listo: {res.get('species_label')} · {res.get('bones')} huesos{extra}")


# --------------------------------------------------------------- exportar
def export(ctx, params: dict) -> None:
    mesh_path = resolve_input(ctx, params)
    formats = params.get("formats") or ["glb", "obj", "fbx"]
    target = params.get("target", "ue5")
    name = "".join(ch for ch in params.get("name", "modelo") if ch.isalnum() or ch in "-_") or "modelo"
    done = []

    texdir = mesh_path.parent / "textures"
    maps: dict[str, Path] = {}  # basecolor/normal/roughness/orm -> PNG a calidad completa
    if texdir.is_dir():
        dst = ctx.dir / "textures"
        dst.mkdir(exist_ok=True)
        for tex in sorted(texdir.glob("T_*.png")):
            p = dst / f"{name}_{tex.name}"
            shutil.copy(tex, p)
            parts = tex.stem.split("_")  # T_BaseColor_2k, T_NormalBaked_4k…
            kind = (parts[-2] if len(parts) > 2 and parts[-1][:-1].isdigit() else parts[1]).lower()
            maps[kind] = p
            ctx.add_output(f"tex_{kind}", p)
        done.append("texturas PNG")
    if "glb" in formats:
        p = ctx.dir / f"{name}.glb"
        shutil.copy(mesh_path, p)
        ctx.add_output("glb", p)
        done.append("GLB")
    if "obj" in formats:
        ctx.progress(0.3, "Exportando OBJ")
        objdir = ctx.dir / "obj"
        objdir.mkdir(exist_ok=True)
        p = objdir / f"{name}.obj"
        load_mesh(mesh_path).export(str(p), file_type="obj")
        ctx.add_output("obj", p)
        # .mtl y texturas que trimesh escribe junto al .obj
        for i, extra in enumerate(sorted(objdir.iterdir())):
            if extra != p:
                ctx.add_output(f"obj_extra{i}", extra)
        done.append("OBJ")
    if "fbx" in formats:
        ctx.progress(0.6, f"Exportando FBX para {target.upper()} (Blender)")
        p = ctx.dir / f"{name}.fbx"
        blender_ops.run("export_fbx.py", {"input": str(mesh_path), "output": str(p), "target": target})
        ctx.add_output("fbx", p)
        done.append("FBX")
    if "blend" in formats:
        ctx.progress(0.75, "Guardando .blend con texturas empaquetadas (Blender)")
        p = ctx.dir / f"{name}.blend"
        blender_ops.run("export_blend.py", {
            "input": str(mesh_path), "output": str(p), "name": name,
            "textures": {k: str(v) for k, v in maps.items()},
        })
        ctx.add_output("blend", p)
        done.append(".blend")
    if "ue5" in formats:
        ctx.progress(0.85, "Armando paquete para Unreal Engine 5")
        ue5_package(ctx, mesh_path, name, maps)
        done.append("paquete UE5")
    ctx.progress(1.0, "Exportado: " + ", ".join(done))


UE5_TEMPLATE = config.ROOT / "server" / "templates" / "ue5_import.py.tmpl"


def ue5_package(ctx, mesh_path: Path, name: str, maps: dict) -> Path:
    """Carpeta con malla + texturas + script que las importa y arma el material en UE5.

    Con Blender la malla va en FBX (escala y ejes de UE5, sin texturas incrustadas para no
    duplicarlas). Sin Blender va el GLB, que UE5 importa directo (Interchange).
    """
    pkg = ctx.dir / "ue5"
    pkg.mkdir(exist_ok=True)
    if blender_ops.available():
        mesh = pkg / f"{name}.fbx"
        blender_ops.run("export_fbx.py", {"input": str(mesh_path), "output": str(mesh),
                                          "target": "ue5", "embed": False})
    else:
        mesh = pkg / f"{name}.glb"
        shutil.copy(mesh_path, mesh)
    ctx.add_output("ue5_mesh", mesh)
    for kind in ("basecolor", "normal", "orm"):
        if kind in maps:
            p = pkg / maps[kind].name
            shutil.copy(maps[kind], p)
            ctx.add_output(f"ue5_tex_{kind}", p)
    script = pkg / f"importar_{name}_ue5.py"
    script.write_text(UE5_TEMPLATE.read_text(encoding="utf-8").replace("__NAME__", name), encoding="utf-8")
    ctx.add_output("ue5_script", script)
    return pkg


# -------------------------------------------------------- mejorar textura
def texture_upscale(ctx, params: dict) -> None:
    from . import texture_up

    mesh_path = resolve_input(ctx, params)
    out = texture_up.run(ctx, mesh_path, params, use_gpu(params.get("engine", "auto")))
    finish_mesh(ctx, out)
    size = ctx.job.params.get("_texture_size", ["?", "?"])
    ctx.progress(1.0, f"Textura {size[0]}×{size[1]} con {ctx.job.params.get('_texture_method')}")


# ------------------------------------------------------- low → high poly
def upres(ctx, params: dict) -> None:
    """Sube un low poly a high poly y, si se pide, hornea el detalle de vuelta al low poly."""
    from . import highpoly as up

    low_path = resolve_input(ctx, params)
    low = load_mesh(low_path)
    mode = params.get("mode", "detail")
    target = up.faces_for(params.get("target_faces", "x16"), len(low.faces))
    high_path = ctx.dir / "high.glb"

    if mode == "ai":
        if not use_gpu(params.get("engine", "auto")):
            raise RuntimeError("Regenerar con IA necesita la GPU NVIDIA. Sin GPU usa el modo "
                               "\"Subdividir y detallar\".")
        image = up.find_reference_image(params.get("source"))
        if image is None:
            raise RuntimeError("No encontré la imagen con la que se generó este modelo. Usa el modo "
                               "\"Subdividir y detallar\" o genera desde Imagen → 3D.")
        from . import gpu_models as gm

        ctx.progress(0.05, "Preparando la imagen de referencia")
        clean = gm.remove_background(image, ctx.dir / "ref_rgba.png")
        octree = int(params.get("octree_resolution") or profiles.get("octree_max"))
        ctx.progress(0.12, f"Regenerando la forma a resolución {octree} (Hunyuan3D 2.1)")
        shape = gm.hunyuan_shape(clean, ctx.dir / "high_shape.glb", variant="2.1",
                                 steps=int(params.get("steps", 50)), octree_resolution=octree,
                                 seed=int(params.get("seed", 1234)))
        if params.get("texture", True):
            gm.unload_all()
            ctx.progress(0.55, "Texturizando el high poly")
            gm.hunyuan_paint(shape, clean, high_path)
        else:
            shutil.copy(shape, high_path)
        high = load_mesh(high_path)
        how = f"IA (octree {octree})"
    else:
        high, levels = up.subdivide_detail(
            low, target, smooth=float(params.get("smooth", 0.3)), detail=float(params.get("detail", 1.0)),
            progress=ctx.progress)
        ctx.progress(0.7, f"Guardando high poly ({len(high.faces):,} caras)")
        high.export(str(high_path), file_type="glb")
        how = f"subdivisión ×{4 ** levels}"
    finish_mesh(ctx, high_path)

    if params.get("bake", True):
        res = int(params.get("bake_resolution", 2048))

        def prog(f, m):
            ctx.progress(0.75 + 0.22 * f, m)

        nrm, disp, span, cover = up.bake(low, high, res, prog)
        texdir = ctx.dir / "textures"
        texdir.mkdir(exist_ok=True)
        tag = f"{res // 1024}k"
        np_ = texdir / f"T_NormalBaked_{tag}.png"
        dp = texdir / f"T_Displacement_{tag}.png"
        nrm.save(np_, compress_level=3)
        disp.save(dp)
        ctx.add_output("tex_normalbaked", np_)
        ctx.add_output("tex_displacement", dp)
        # Low poly con el normal map horneado: el modelo ligero para el juego.
        uv, material = up._uv_and_material(low)
        mat = trimesh.visual.material.PBRMaterial(
            doubleSided=True,
            baseColorTexture=up._base_image(material),
            metallicRoughnessTexture=getattr(material, "metallicRoughnessTexture", None),
            metallicFactor=getattr(material, "metallicFactor", None) if material is not None else 0.0,
            roughnessFactor=getattr(material, "roughnessFactor", None) if material is not None else 0.8,
            normalTexture=nrm,
        )
        baked = low.copy()
        baked.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        low_out = ctx.dir / "low_baked.glb"
        baked.export(str(low_out), file_type="glb")
        finish_mesh(ctx, low_out, "low")
        ctx.job.params["_displacement_scale"] = span
        ctx.job.params["_bake_coverage"] = round(cover, 3)
        how += f", horneado {tag} (desplazamiento ±{span:.4f} m)"
    ctx.progress(1.0, f"High poly: {len(high.faces):,} caras con {how}")


# --------------------------------------------------------------- importar
def import_model(ctx, params: dict) -> None:
    """Convierte un modelo del disco (GLB/OBJ/FBX/PLY) a GLB para verlo y encadenarlo."""
    src = resolve_input(ctx, params)
    out = ctx.dir / "model.glb"
    if src.suffix.lower() in (".glb", ".vrm"):  # un .vrm es un GLB con la extensión VRM: se guarda igual
        shutil.copy(src, out)
    elif src.suffix.lower() == ".fbx":
        ctx.progress(0.3, "Convirtiendo FBX con Blender")
        blender_ops.run("convert_glb.py", {"input": str(src), "output": str(out)})
    else:
        save_glb(load_mesh(src), out)
    finish_mesh(ctx, out)
    ctx.progress(1.0, f"Importado {src.name}")


# ------------------------------------------------------------- impresión 3D / UV / transformar
def print3d(ctx, params: dict) -> None:
    """Revisa si se puede imprimir y exporta STL / 3MF en milímetros (Z hacia arriba, apoyado en la cama).
    height_mm: alto final. min_wall_mm: pared mínima de tu impresora (≈ diámetro de la boquilla).
    repair: tapar huecos y orientar caras. formats: ["stl", "3mf"] (vacío = sólo revisar)."""
    from . import print_check as P

    mesh_path = resolve_input(ctx, params)
    ctx.progress(0.05, "Cargando el modelo")
    m = P.to_print_space(load_mesh(mesh_path), float(params.get("height_mm") or 100))
    if params.get("repair"):
        ctx.progress(0.15, "Reparando: uniendo vértices, orientando caras y tapando huecos")
        m = P.repair(m)
    ctx.progress(0.3, "Revisando huecos, paredes delgadas y voladizos")
    rep = P.analyze(m, float(params.get("min_wall_mm") or 1.0))
    name = "".join(ch for ch in str(params.get("name") or "modelo") if ch.isalnum() or ch in "-_") or "modelo"
    formats = [f for f in (params.get("formats") or []) if f in ("stl", "3mf")]
    if "stl" in formats:
        ctx.progress(0.8, "Exportando STL")
        p = ctx.dir / f"{name}.stl"
        m.export(str(p), file_type="stl")
        ctx.add_output("stl", p)
    if "3mf" in formats:
        ctx.progress(0.9, "Exportando 3MF")
        ctx.add_output("3mf", P.export_3mf(m, ctx.dir / f"{name}.3mf", name))
    ctx.job.params["_print"] = rep
    ctx.progress(1.0, P.summary(rep) + (" · " + " ".join(rep["issues"]) if rep["issues"] else ""))


def smart_uv(ctx, params: dict) -> None:
    """Rehace las UV en islas limpias (xatlas o Smart UV de Blender) y hornea la textura a esas UV.
    Mantiene la forma (no reduce). resolution: tamaño del mapa."""
    src = resolve_input(ctx, params)
    faces = len(load_mesh(src).faces)
    maps = params.get("maps") or ["basecolor", "normal", "roughness", "metallic"]
    bake(ctx, {**params, "target_faces": max(faces, 500), "quads": False, "maps": maps, "_uv": True})


def transform_model(ctx, params: dict) -> None:
    """Aplica al archivo la posición, rotación y escala que pusiste en el visor (matrix: 16 números,
    por columnas, como three.js). Conserva texturas, esqueleto y shape keys."""
    from .. import vrm

    src = resolve_input(ctx, params)
    mat = [float(x) for x in (params.get("matrix") or [])]
    if len(mat) != 16:
        raise ValueError("Falta la matriz de transformación (16 números)")
    glb = src
    if src.suffix.lower() != ".glb":
        glb = save_glb(load_mesh(src), ctx.dir / "src.glb")
    gltf, binc = vrm.read_glb(glb)
    scene = gltf.get("scenes", [{}])[gltf.get("scene", 0)]
    gltf["nodes"].append({"name": "CRONO_Transform", "matrix": mat, "children": list(scene.get("nodes", []))})
    scene["nodes"] = [len(gltf["nodes"]) - 1]
    out = ctx.dir / "model.glb"
    vrm.write_glb(out, gltf, binc)
    if (src.parent / "textures").is_dir():
        shutil.copytree(src.parent / "textures", ctx.dir / "textures", dirs_exist_ok=True)
    finish_mesh(ctx, out)
    ctx.progress(1.0, "Listo: posición, rotación y escala aplicadas al modelo")


def _drop_unused_images(gltf: dict, binc: bytearray) -> tuple[dict, bytearray]:
    """Quita las imágenes que ya no usa ninguna textura y compacta el buffer (si no, cada guardado
    dejaría la textura vieja dentro del archivo)."""
    used_img = {t.get("source") for t in gltf.get("textures", [])}
    for t in gltf.get("textures", []):
        for ext in (t.get("extensions") or {}).values():
            used_img.add(ext.get("source"))
    images = gltf.get("images", [])
    keep = [i for i in range(len(images)) if i in used_img]
    remap_img = {old: new for new, old in enumerate(keep)}
    if images:
        gltf["images"] = [images[i] for i in keep]
    for t in gltf.get("textures", []):
        if t.get("source") is not None:
            t["source"] = remap_img[t["source"]]
        for ext in (t.get("extensions") or {}).values():
            if ext.get("source") is not None:
                ext["source"] = remap_img[ext["source"]]

    refs = []  # todos los dicts que apuntan a un bufferView (accesores, imágenes, extensiones)

    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("bufferView"), int):
                refs.append(o)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk({k: v for k, v in gltf.items() if k != "bufferViews"})
    new_bin, new_bvs, remap = bytearray(), [], {}
    for old in sorted({r["bufferView"] for r in refs}):
        bv = dict(gltf["bufferViews"][old])
        start = bv.get("byteOffset", 0)
        new_bin += b"\x00" * (-len(new_bin) % 16)
        chunk = binc[start:start + bv["byteLength"]]
        bv["byteOffset"] = len(new_bin)
        new_bin += chunk
        remap[old] = len(new_bvs)
        new_bvs.append(bv)
    for r in refs:
        r["bufferView"] = remap[r["bufferView"]]
    gltf["bufferViews"] = new_bvs
    return gltf, new_bin


def mocap(ctx, params: dict) -> None:
    """Animación desde video: params["video"] (archivo subido) + el modelo riggeado (humanoide de CRONO).
    name: nombre del clip. mirror: video de webcam en espejo. max_seconds: cuánto video leer.
    move_root: que el cuerpo se desplace (pasos, saltos). MediaPipe corre en CPU con o sin GPU."""
    from . import motion_capture as MC

    if not MC.ready():
        raise RuntimeError("Falta «Animación desde video (MediaPipe Pose)» en Requisitos.")
    if not blender_ops.available():
        raise RuntimeError("La animación desde video usa Blender: instálalo en Requisitos.")
    mesh_path = resolve_input(ctx, params)
    video = resolve_input(ctx, params, key="video", source_key="source_video")
    ctx.progress(0.02, "Leyendo el movimiento del video")
    data = MC.extract(video, max_seconds=float(params.get("max_seconds") or 30),
                      use_mirror=bool(params.get("mirror")), move_root=bool(params.get("move_root", True)),
                      progress=lambda f, m: ctx.progress(0.02 + 0.6 * f, m))
    frames = MC.save(data, ctx.dir / "movimiento.json")
    ctx.add_output("motion", frames)
    name = str(params.get("name") or "Video").strip()[:40] or "Video"
    ctx.progress(0.65, f"Pasando {data['total']} cuadros al esqueleto (Blender)")
    out, fbx = ctx.dir / "animated.glb", ctx.dir / "animated.fbx"
    res = blender_ops.run("mocap.py", {"input": str(mesh_path), "output": str(out), "fbx_output": str(fbx),
                                       "frames": str(frames), "clip": name, "target": params.get("target", "ue5")})
    finish_mesh(ctx, out)
    if fbx.exists():
        ctx.add_output("fbx", fbx)
    lost = data["total"] - data["found"]
    miss = f" · en {lost} cuadros no se vio a la persona (se rellenaron)" if lost else ""
    ctx.progress(1.0, f"Listo: clip «{res.get('clip', name)}» de {res.get('seconds', 0)} s "
                      f"({data['total']} cuadros){miss}")


def edit_model(ctx, params: dict) -> None:
    """Aplica al GLB lo que pintaste o esculpiste en el visor (params["edit"]: id de /edits).

    Posiciones y normales nuevas por primitiva; la pintura es una capa transparente que se agranda a
    la resolución original de la textura y se pone encima. Lo demás (esqueleto, shape keys) no cambia."""
    import io
    import json as _json
    import re as _re

    from PIL import Image

    from .. import vrm

    eid = str(params.get("edit") or "")
    if not _re.fullmatch(r"[0-9a-f]{6,32}", eid):
        raise ValueError("Falta el id de la edición")
    d = config.DATA_DIR / "edits" / eid
    man = _json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    src = resolve_input(ctx, params)
    if src.suffix.lower() != ".glb":
        raise ValueError("Para guardar lo editado, el modelo tiene que ser GLB")
    gltf, binc = vrm.read_glb(src)
    ctx.progress(0.2, "Aplicando la forma nueva")
    for m in man.get("meshes", []):
        prim = gltf["meshes"][int(m["mesh"])]["primitives"][int(m.get("primitive") or 0)]
        attrs = prim["attributes"]
        count = gltf["accessors"][attrs["POSITION"]]["count"]
        pos = np.frombuffer((d / Path(m["pos"]).name).read_bytes(), "<f4").reshape(-1, 3)
        if len(pos) != count:
            raise ValueError("La edición no corresponde a este modelo (cambió el número de vértices)")
        ai = vrm.add_acc(gltf, binc, pos, "VEC3")
        gltf["accessors"][ai]["min"] = [float(x) for x in pos.min(0)]
        gltf["accessors"][ai]["max"] = [float(x) for x in pos.max(0)]
        attrs["POSITION"] = ai
        nor = np.frombuffer((d / Path(m["nor"]).name).read_bytes(), "<f4").reshape(-1, 3)
        if len(nor) == count and ("NORMAL" in attrs or m.get("normals")):
            attrs["NORMAL"] = vrm.add_acc(gltf, binc, nor, "VEC3")
    ctx.progress(0.5, "Pintando la textura")
    for t in man.get("textures", []):
        tex = gltf["textures"][int(t["texture"])]
        img_i = tex.get("source")
        if img_i is None:
            for ext in (tex.get("extensions") or {}).values():
                img_i = ext.get("source", img_i)
        im = gltf["images"][img_i]
        if "bufferView" in im:
            bv = gltf["bufferViews"][im["bufferView"]]
            raw = bytes(binc[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]])
        else:
            raw = (src.parent / im["uri"]).read_bytes()
        base = Image.open(io.BytesIO(raw)).convert("RGBA")
        layer = Image.open(d / Path(t["layer"]).name).convert("RGBA").resize(base.size, Image.LANCZOS)
        out_img = Image.alpha_composite(base, layer)
        if Image.open(io.BytesIO(raw)).mode in ("RGB", "L", "P"):
            out_img = out_img.convert("RGB")
        buf = io.BytesIO()
        out_img.save(buf, "PNG", optimize=False)
        data = buf.getvalue()
        binc += b"\x00" * (-len(binc) % 4)
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(binc), "byteLength": len(data)})
        binc += data
        gltf["images"].append({"bufferView": len(gltf["bufferViews"]) - 1, "mimeType": "image/png",
                               "name": f"{im.get('name') or 'textura'}_pintada"})
        tex["source"] = len(gltf["images"]) - 1
        tex.pop("extensions", None)
    gltf, binc = _drop_unused_images(gltf, binc)
    out = ctx.dir / "model.glb"
    vrm.write_glb(out, gltf, binc)
    if (src.parent / "textures").is_dir():
        shutil.copytree(src.parent / "textures", ctx.dir / "textures", dirs_exist_ok=True)
    finish_mesh(ctx, out)
    parts = []
    if man.get("meshes"):
        parts.append("forma")
    if man.get("textures"):
        parts.append("pintura")
    ctx.progress(1.0, "Listo: guardé " + " y ".join(parts) + " como versión nueva")


RUNNERS = {
    "import": import_model,
    "image_to_3d": image_to_3d,
    "text_to_3d": text_to_3d,
    "texture": texture,
    "texture_upscale": texture_upscale,
    "upres": upres,
    "remesh": remesh,
    "gameready": gameready,
    "bake": bake,
    "parts": separate_parts,
    "rig": rig,
    "vtuber": vtuber,
    "vtuber2d": vtuber2d,
    "vtuber_character": vtuber_character,
    "vtuber3d": vtuber3d,
    "vtuber_psd": vtuber_psd,
    "export": export,
    "print3d": print3d,
    "uv": smart_uv,
    "transform": transform_model,
    "edit": edit_model,
    "mocap": mocap,
}
