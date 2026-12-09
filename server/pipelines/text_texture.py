"""Texturizar con texto: «armadura oxidada», «estilo caricatura»…

1. Se dibuja el modelo de frente en gris (sombreado por sus normales), sin GPU. El frente se
   busca comparando con la foto con la que se generó (si la hay).
2. La IA pinta esa imagen según el texto conservando la silueta (imagen a imagen):
   GPU: SDXL-Turbo a 768 px; CPU: SD-Turbo a 512 px.
3. Esa imagen pasa al texturizado normal: Hunyuan3D paint en GPU, proyección en CPU.
"""
from __future__ import annotations

from pathlib import Path

import json

import numpy as np
import trimesh
from PIL import Image

STYLE = ("{prompt}, same object and pose, fully textured, detailed materials, front view, "
         "plain white background, soft studio lighting, 3D game asset")


def render_view(mesh: trimesh.Trimesh, az: float, size: int = 768, samples: int = 600_000,
                colored: bool = False) -> Image.Image:
    """El modelo visto desde az (0: cámara en +Z; 180: cámara en -Z), Y arriba. Gris con luz suave,
    o con sus colores (colored) para compararlo con una foto."""
    from . import character_parts as CP

    if colored:
        pts, face, col = CP._surface_samples(mesh, samples)
    else:
        pts, face = trimesh.sample.sample_surface(mesh, samples, seed=0)
        d = np.array([np.sin(np.radians(az)), 0.0, np.cos(np.radians(az))])
        light = d * 0.75 + np.array([0.0, 0.55, 0.0]) + np.cross([0.0, 1.0, 0.0], d) * 0.35
        light /= np.linalg.norm(light)
        shade = 0.35 + 0.65 * np.clip(mesh.face_normals[face] @ light, 0, 1)
        col = np.repeat((shade * 200 + 30).clip(0, 255).astype(np.uint8)[:, None], 3, 1)
    lo, hi = mesh.bounds
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
    return Image.fromarray(CP._render(pts, col, center, radius, az, 0, size)[0])


def front_azimuth(mesh: trimesh.Trimesh, source: str | None, side: str = "auto") -> float:
    """¿Desde dónde se ve el frente? Con la foto con la que se generó el modelo se compara cada lado;
    sin foto se usa el de los modelos de la app (miran hacia -Z)."""
    if side == "front_pz":
        return 0.0
    if side == "front_nz":
        return 180.0
    from .highpoly import find_reference_image

    ref = find_reference_image(source)
    if ref is None or not ref.exists():
        return 180.0
    def norm(img: Image.Image) -> np.ndarray:
        """Sobre blanco, recortado a la figura y a un tamaño fijo: así se comparan aunque el encuadre cambie."""
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(white, rgba).convert("RGB")
        arr = np.asarray(rgb, np.float32)
        ys, xs = np.where(arr.min(2) < 245)
        if len(xs):
            rgb = rgb.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        return np.asarray(rgb.resize((64, 128)), np.float32)

    try:
        photo = norm(Image.open(ref))
        best, best_az = None, 180.0
        for az in (0.0, 180.0):
            view = norm(render_view(mesh, az, 256, 150_000, colored=True))
            err = float(np.abs(view - photo).mean())
            if best is None or err < best:
                best, best_az = err, az
        return best_az
    except Exception:  # noqa: BLE001
        return 180.0


def project(mesh: trimesh.Trimesh, image: Path, az: float) -> trimesh.Trimesh:
    """Sin GPU: pega la imagen sobre el modelo con la misma cámara con la que se dibujó, así cada
    pixel cae justo en su lugar (la espalda recibe la misma imagen, como una calcomanía)."""
    from . import character_parts as CP

    mesh = mesh.copy()
    img = Image.open(image).convert("RGB")
    _, r, u = CP._frame(az, 0)
    lo, hi = mesh.bounds
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
    q = mesh.vertices - center
    uv = np.column_stack([((q @ r) / radius * 0.92 + 1) * 0.5, ((q @ u) / radius * 0.92 + 1) * 0.5])
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=img, roughnessFactor=0.8)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv.clip(0, 1), material=material)
    return mesh


def reference(mesh_path: Path, prompt: str, out: Path, use_gpu: bool, seed: int = 1234,
              strength: float = 0.6, source: str | None = None, side: str = "auto") -> Path:
    from ..meshio_utils import load_mesh

    mesh = load_mesh(mesh_path)
    size = 768 if use_gpu else 512
    az = front_azimuth(mesh, source, side)
    out.with_name("vista.json").write_text(json.dumps({"az": az}), encoding="utf-8")
    base = render_view(mesh, az, size)
    base.save(out.with_name("render_gris.png"))
    text = STYLE.format(prompt=prompt.strip())
    if use_gpu:
        from . import gpu_models as gm

        return gm.image_to_image(text, base, out, strength=strength, seed=seed)
    from . import cpu_models as cm

    return cm.image_to_image(text, base, out, strength=strength, seed=seed)
