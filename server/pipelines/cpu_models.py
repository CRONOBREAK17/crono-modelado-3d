"""Modelos de IA que corren SIN GPU (CPU): lentos, pero reales.

Pensado para probar todo el flujo en una laptop sin NVIDIA:
  - Imagen→3D: TripoSR (VAST-AI + Stability AI, licencia MIT), con textura horneada.
  - Texto→imagen: SD-Turbo (1 paso, 512 px).
  - Quitar fondo: rembg (U²-Net en ONNX).

Se instala con setup_cpu.ps1 en .venv_cpu (Python 3.11 + PyTorch para CPU).
TripoSR usa torchmcubes (extensión compilada); aquí se sustituye por el
marching cubes de scikit-image para no compilar nada.
"""
from __future__ import annotations

import os
import sys
import time
import types
from pathlib import Path

from .. import config

VENDOR = config.ROOT / "vendor"
TRIPOSR_REPO = "stabilityai/TripoSR"
TURBO_REPO = "stabilityai/sd-turbo"

_CACHE: dict[str, object] = {}


def _local(repo: str, must: str) -> str:
    """Carpeta descargada desde Requisitos (models/<repo>) o, si no está, el id de Hugging Face."""
    d = config.MODELS_DIR / repo
    return str(d) if (d / must).exists() else repo


def weights_ready() -> bool:
    """Los pesos de TripoSR ya están en disco (descargados desde Requisitos o en la caché de HF)."""
    if (config.MODELS_DIR / TRIPOSR_REPO / "model.ckpt").exists():
        return True
    hub = config.MODELS_DIR / "hf" / "hub" / "models--stabilityai--TripoSR"
    return any(hub.glob("snapshots/*/model.ckpt"))


def turbo_ready() -> bool:
    if (config.MODELS_DIR / TURBO_REPO / "model_index.json").exists():
        return True
    return any((config.MODELS_DIR / "hf" / "hub" / "models--stabilityai--sd-turbo").glob("snapshots/*/model_index.json"))


def available() -> bool:
    """Hay motor de CPU si están torch, el repo de TripoSR y sus dependencias."""
    if not (VENDOR / "TripoSR" / "tsr").is_dir():
        return False
    try:
        import importlib.util as u

        return all(u.find_spec(m) for m in ("torch", "omegaconf", "einops", "transformers", "skimage"))
    except Exception:
        return False


def _threads() -> None:
    import torch

    n = max(1, (os.cpu_count() or 4))
    torch.set_num_threads(n)


def _mc_shim() -> None:
    """Módulo 'torchmcubes' falso con la misma firma, hecho con scikit-image."""
    if "torchmcubes" in sys.modules:
        return
    import numpy as np
    import torch
    from skimage import measure

    def marching_cubes(vol, thresh):
        v = vol.detach().cpu().numpy().astype(np.float32)
        verts, faces, _n, _v = measure.marching_cubes(v, level=thresh)
        # torchmcubes devuelve (x, y, z) = índices al revés que scikit-image.
        verts = np.ascontiguousarray(verts[:, ::-1])
        faces = np.ascontiguousarray(faces[:, ::-1])  # mismo sentido de giro que torchmcubes
        return torch.from_numpy(verts.copy()), torch.from_numpy(faces.astype(np.int64))

    mod = types.ModuleType("torchmcubes")
    mod.marching_cubes = marching_cubes
    sys.modules["torchmcubes"] = mod


def _env() -> None:
    os.environ.setdefault("HF_HOME", str(config.MODELS_DIR / "hf"))


def _tsr():
    if "tsr" not in _CACHE:
        _CACHE.clear()
        _env()
        _mc_shim()
        _threads()
        path = str(VENDOR / "TripoSR")
        if path not in sys.path:
            sys.path.insert(0, path)
        from tsr.system import TSR  # type: ignore

        model = TSR.from_pretrained(_local(TRIPOSR_REPO, "model.ckpt"), config_name="config.yaml", weight_name="model.ckpt")
        model.renderer.set_chunk_size(8192)
        model.to("cpu")
        _CACHE["tsr"] = model
    return _CACHE["tsr"]


def unload_all() -> None:
    _CACHE.clear()
    import gc

    gc.collect()


def remove_background(image_path: Path, out_path: Path) -> Path:
    from PIL import Image

    img = Image.open(image_path)
    if img.mode == "RGBA" and img.getextrema()[3][0] < 250:
        img.save(out_path)
        return out_path
    os.environ.setdefault("U2NET_HOME", str(config.MODELS_DIR / "rembg"))
    from rembg import remove  # type: ignore

    remove(img.convert("RGB")).save(out_path)
    return out_path


def _prep(rgba_path: Path, ratio: float = 0.85):
    """Centra el objeto sobre fondo gris como espera TripoSR."""
    import numpy as np
    from PIL import Image

    img = Image.open(rgba_path).convert("RGBA")
    a = np.asarray(img)
    ys, xs = np.nonzero(a[..., 3] > 10)
    if len(xs):
        img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    side = int(max(img.size) / ratio)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    arr = np.asarray(canvas).astype(np.float32) / 255.0
    rgb = arr[..., :3] * arr[..., 3:4] + 0.5 * (1 - arr[..., 3:4])
    return Image.fromarray((rgb * 255).astype(np.uint8))


# TripoSR siempre da lo mismo con la misma imagen (no usa semilla). Para "variaciones" en CPU se
# cambia el encuadre (cuánto ocupa el objeto) y el umbral de densidad: formas distintas de verdad.
VARIATIONS = [(0.85, 25.0), (0.75, 25.0), (0.92, 25.0), (0.85, 18.0), (0.85, 32.0), (0.7, 22.0),
              (0.95, 30.0), (0.8, 28.0)]


def triposr(rgba_path: Path, out_path: Path, resolution: int = 256, texture_size: int = 1024,
            progress=None, variation: int = 0) -> Path:
    """Imagen (con fondo quitado) → GLB texturizado. Unos minutos en CPU."""
    import torch

    say = progress or (lambda *_: None)
    t0 = time.time()
    model = _tsr()
    ratio, threshold = VARIATIONS[int(variation) % len(VARIATIONS)]
    img = _prep(rgba_path, ratio)
    say(0.35, "Prediciendo el volumen 3D (TripoSR en CPU)" + (f", variación {variation}" if variation else ""))
    with torch.no_grad():
        scene_codes = model([img], device="cpu")
    say(0.6, f"Extrayendo la malla (rejilla {resolution}³)")
    with torch.no_grad():
        mesh = model.extract_mesh(scene_codes, has_vertex_color=False, resolution=resolution,
                                  threshold=threshold)[0]

    say(0.72, f"Desplegando UV y horneando textura {texture_size}px")
    try:
        out = _bake(mesh, model, scene_codes[0], texture_size)
    except Exception as exc:  # sin OpenGL: colores por vértice
        say(0.8, f"Sin horneado OpenGL ({exc.__class__.__name__}); uso colores por vértice")
        with torch.no_grad():
            mesh = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=resolution,
                                      threshold=threshold)[0]
        out = mesh
    _orient(out).export(out_path)
    say(0.95, f"Malla lista en {time.time() - t0:.0f} s")
    return out_path


# Orientación de la demo oficial (tsr.utils.to_gradio_3d_orientation): Y arriba, de frente.
def _rotation():
    import numpy as np
    import trimesh

    rot = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    return trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]) @ rot


def _orient(mesh):
    mesh.apply_transform(_rotation())
    b = mesh.bounds
    mesh.apply_translation([-b.mean(0)[0], -b[0][1], -b.mean(0)[2]])
    return mesh


def _textured(mesh, vmapping, indices, uvs, colors):
    import numpy as np
    import trimesh
    from PIL import Image

    tex = Image.fromarray((np.clip(colors, 0, 1) * 255).astype(np.uint8)).transpose(Image.FLIP_TOP_BOTTOM)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=0.9)
    visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    return trimesh.Trimesh(vertices=mesh.vertices[vmapping], faces=indices, visual=visual, process=False)


def _bake(mesh, model, scene_code, texture_size: int):
    from tsr.bake_texture import bake_texture  # type: ignore

    bake = bake_texture(mesh, model, scene_code, texture_size)
    return _textured(mesh, bake["vmapping"], bake["indices"], bake["uvs"], bake["colors"][..., :3])


def _query(model, scene_code, pts, key: str, chunk: int = 262144):
    """Consulta el campo de TripoSR (densidad o color) en puntos de su propio espacio."""
    import numpy as np
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(pts), chunk):
            t = torch.from_numpy(np.ascontiguousarray(pts[i:i + chunk], dtype=np.float32))
            out.append(model.renderer.query_triplane(model.decoder, t, scene_code)[key].cpu().numpy())
    return np.concatenate(out, 0)


def triposr_multiview(views: dict, out_path: Path, grid_res: int = 160, texture_size: int = 1024,
                      progress=None) -> dict:
    """Varias vistas (RGBA sin fondo) → GLB. TripoSR con el frente, tallado con las demás siluetas
    y textura proyectada desde todas las fotos. Devuelve un resumen de lo que hizo."""
    import numpy as np
    import torch
    import trimesh

    from . import multiview as mv

    say = progress or (lambda *_: None)
    t0 = time.time()
    model = _tsr()
    say(0.3, "Prediciendo el volumen con la vista de frente (TripoSR en CPU)")
    with torch.no_grad():
        scene_codes = model([_prep(views["front"])], device="cpu")
    code = scene_codes[0]
    R = _rotation()[:3, :3]
    radius = float(model.renderer.cfg.radius)

    say(0.45, f"Muestreando el volumen en una rejilla {grid_res}³")

    def sample(grid):
        pts = grid.points()
        tsr = pts @ R
        dens = _query(model, code, tsr, "density_act")
        dens[(np.abs(tsr) > radius * 0.97).any(1)] = 0.0  # fuera del cubo de TripoSR sólo hay ruido
        return mv.largest_part(dens.reshape((grid.n,) * 3) > 25.0)

    # Primero una pasada gruesa para encontrar el objeto; luego la rejilla fina a su alrededor.
    coarse = mv.Grid(np.full(3, -radius), np.full(3, radius), 64, pad=1.0)
    occ0 = sample(coarse)
    if occ0.sum() < 20:
        raise RuntimeError("TripoSR no encontró un objeto en la vista de frente.")
    idx = np.argwhere(occ0)
    lo = coarse.origin + idx.min(0) * coarse.pitch
    hi = coarse.origin + (idx.max(0) + 1) * coarse.pitch
    grid = mv.Grid(lo, hi, grid_res, pad=1.35)
    occ = sample(grid)

    loaded = {k: mv.load_view(p) for k, p in views.items()}
    dirs = mv.choose_directions(grid, occ, loaded)
    maps = {k: mv.ViewMap(grid, occ, dirs[k], *loaded[k]) for k in loaded}
    say(0.55, "Tallando la forma con las siluetas de " + ", ".join(mv.VIEW_LABEL[k] for k in loaded))
    before = int(occ.sum())
    carved = mv.carve(grid, occ, maps)
    agree = {k: round(mv.iou(maps[k].hull_2d(), mv.project(carved, dirs[k])), 3) for k in maps}
    verts, faces, field = mv.surface(grid, carved)
    mesh = trimesh.Trimesh(verts @ R, faces, process=True)  # al espacio de TripoSR para hornear
    if mesh.volume < 0:  # caras hacia dentro: darles la vuelta
        mesh.invert()
    if len(mesh.faces) > 120000:
        import fast_simplification

        v, f = fast_simplification.simplify(mesh.vertices, mesh.faces, target_reduction=1 - 120000 / len(mesh.faces))
        mesh = trimesh.Trimesh(v, f, process=True)

    say(0.7, f"Desplegando UV y proyectando la textura desde {len(maps)} fotos")
    from tsr.bake_texture import make_atlas, rasterize_position_atlas  # type: ignore

    atlas = make_atlas(mesh, texture_size, 2)
    pos = rasterize_position_atlas(mesh, atlas["vmapping"], atlas["indices"], atlas["uvs"], texture_size, 2)
    flat = pos.reshape(-1, 4)
    used = flat[:, 3] > 0
    tsr_pts = flat[used, :3]
    base = _query(model, code, tsr_pts, "color")
    rgb, w = mv.project_colors(grid, field, carved, maps, tsr_pts @ R.T)
    a = np.clip(w / 0.35, 0, 1)[:, None]
    colors = np.zeros((len(flat), 3), np.float32)
    colors[used] = a * rgb + (1 - a) * base
    out = _textured(mesh, atlas["vmapping"], atlas["indices"], atlas["uvs"],
                    colors.reshape(texture_size, texture_size, 3))
    _orient(out).export(out_path)
    say(0.95, f"Malla lista en {time.time() - t0:.0f} s")
    return {
        "views": list(loaded), "directions": {k: dirs[k].tolist() for k in dirs},
        "silhouette_match": agree, "voxels_before": before, "voxels_after": int(carved.sum()),
        "projected_share": round(float((w > 0.05).mean()), 3),
    }


def text_to_image(prompt: str, out_path: Path, seed: int = 1234) -> Path:
    """SD-Turbo en CPU: 1 paso a 512 px (≈10-40 s)."""
    import torch
    from diffusers import AutoPipelineForText2Image  # type: ignore

    _env()
    _threads()
    if "turbo" not in _CACHE:
        _CACHE.clear()
        pipe = AutoPipelineForText2Image.from_pretrained(_local(TURBO_REPO, "model_index.json"), torch_dtype=torch.float32, variant="fp16")
        pipe.set_progress_bar_config(disable=True)
        _CACHE["turbo"] = pipe
    pipe = _CACHE["turbo"]
    full = f"{prompt}, single object, centered, full view, plain white background, studio lighting, 3d render"
    g = torch.Generator("cpu").manual_seed(seed)
    img = pipe(prompt=full, num_inference_steps=1, guidance_scale=0.0, width=512, height=512, generator=g).images[0]
    img.save(out_path)
    return out_path


def vtuber_image(prompt: str, out_path: Path, seed: int = 1234) -> Path:
    """Personaje anime de frente para VTuber 2D con SD-Turbo en CPU (2 pasos, 512 px)."""
    import torch

    _env()
    _threads()
    if "turbo" not in _CACHE:
        from diffusers import AutoPipelineForText2Image  # type: ignore

        _CACHE.clear()
        pipe = AutoPipelineForText2Image.from_pretrained(_local(TURBO_REPO, "model_index.json"), torch_dtype=torch.float32, variant="fp16")
        pipe.set_progress_bar_config(disable=True)
        _CACHE["turbo"] = pipe
    full = (f"anime girl vtuber, {prompt}, upper body portrait, front view, facing viewer, looking at viewer, "
            "full head visible with space above the head, symmetrical face, both eyes visible, mouth closed, "
            "plain white background, clean bold lineart, flat colors, vivid colors, anime style")
    g = torch.Generator("cpu").manual_seed(seed)
    # 4 pasos y vertical: líneas limpias y colores planos (1 paso salía gris y abocetado). Luego se amplía a
    # 1280 px con Lanczos y enfoque: con dibujo plano queda nítido y tarda un instante (Real-ESRGAN en CPU
    # tardaba ~6 min).
    img = _CACHE["turbo"](prompt=full, num_inference_steps=4, guidance_scale=0.0, width=512, height=640,
                          generator=g).images[0]
    from .texture_up import upscale_cpu

    img = upscale_cpu(img, 1280)
    img.save(out_path)
    return out_path


def image_to_image(prompt: str, init, out_path: Path, strength: float = 0.75, seed: int = 1234) -> Path:
    """SD-Turbo imagen a imagen en CPU (512 px, 2 pasos): repinta init según el texto."""
    import torch
    from diffusers import AutoPipelineForImage2Image  # type: ignore

    _env()
    _threads()
    if "turbo_i2i" not in _CACHE:
        _CACHE.clear()
        pipe = AutoPipelineForImage2Image.from_pretrained(_local(TURBO_REPO, "model_index.json"),
                                                          torch_dtype=torch.float32, variant="fp16")
        pipe.set_progress_bar_config(disable=True)
        _CACHE["turbo_i2i"] = pipe
    pipe = _CACHE["turbo_i2i"]
    g = torch.Generator("cpu").manual_seed(seed)
    steps = max(2, int(round(1 / max(strength, 0.25))) + 1)
    img = pipe(prompt=prompt, image=init.convert("RGB").resize((512, 512)), strength=strength,
               num_inference_steps=steps, guidance_scale=0.0, generator=g).images[0]
    img.save(out_path)
    return out_path
