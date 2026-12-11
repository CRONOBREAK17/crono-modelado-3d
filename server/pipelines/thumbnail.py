"""Miniaturas de los trabajos para las tarjetas del historial.

Un modelo 3D se dibuja con puntos sobre su superficie y z-buffer (numpy, sin GPU ni Blender), con su color o
textura y una luz suave. Si el trabajo no tiene malla, se usa su imagen (vista previa, personaje, foto de
entrada). La miniatura se guarda como `thumb.png` en la carpeta del trabajo y se reutiliza.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 256
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")
# Imágenes que valen como miniatura, por orden de preferencia (nombre de salida o prefijo de archivo).
IMG_OUTPUTS = ("preview", "image", "render", "front")
IMG_FILES = ("personaje_", "in_ref", "in_front", "in_", "input")


def _mesh_thumb(mesh_path: Path, size: int) -> Image.Image:
    import trimesh

    from .character_parts import _render, _surface_samples

    m = trimesh.load(str(mesh_path), force="scene")
    mesh = m.dump(concatenate=True) if isinstance(m, trimesh.Scene) else m
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("sin caras")
    lo, hi = mesh.bounds
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
    n = int(min(260_000, max(60_000, mesh.area / (radius ** 2) * 40_000)))
    pts, face, col = _surface_samples(mesh, n)
    # Luz suave: los modelos de la app miran a -Z, así que la cámara va de frente y un poco de lado.
    az, el = 205.0, 16.0
    a, e = np.radians(az), np.radians(el)
    view = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    light = view + np.array([0.35, 0.55, 0.0])
    light /= np.linalg.norm(light)
    nrm = mesh.face_normals[face]
    lam = np.abs(nrm @ light)
    shade = 0.42 + 0.58 * lam
    col = (col.astype(np.float32) * shade[:, None]).clip(0, 255).astype(np.uint8)
    big = size * 2
    img, _, _, _, mask, _ = _render(pts, col, center, radius, az, el, big)
    from scipy import ndimage

    mask = ndimage.binary_closing(mask, iterations=2)
    from PIL import ImageFilter

    img = np.asarray(Image.fromarray(img).filter(ImageFilter.MedianFilter(3)))   # quita el granulado de los puntos
    rgba = np.dstack([img, (mask * 255).astype(np.uint8)])
    return Image.fromarray(rgba, "RGBA").resize((size, size), Image.LANCZOS)


def _image_thumb(path: Path, size: int) -> Image.Image:
    im = Image.open(path).convert("RGBA")
    im.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2), im)
    return canvas


def source_for(job_dir: Path, outputs: dict[str, str], jobs_dir: Path) -> tuple[str, Path] | None:
    """Qué dibujar: ("mesh", ruta) o ("image", ruta). None si no hay nada."""
    mesh = outputs.get("preview") if str(outputs.get("preview", "")).endswith((".glb", ".obj")) else None
    mesh = mesh or outputs.get("mesh")
    if mesh and (jobs_dir / mesh).suffix.lower() in (".glb", ".gltf", ".obj", ".ply", ".stl"):
        return "mesh", jobs_dir / mesh
    if outputs.get("vrm"):
        return "mesh", jobs_dir / outputs["vrm"]
    for k in IMG_OUTPUTS:
        v = outputs.get(k)
        if v and v.lower().endswith(IMG_EXT):
            return "image", jobs_dir / v
    for v in outputs.values():
        if str(v).lower().endswith(IMG_EXT):
            return "image", jobs_dir / v
    if job_dir.is_dir():
        files = sorted(p for p in job_dir.iterdir() if p.suffix.lower() in IMG_EXT and p.name != "thumb.png")
        for pre in IMG_FILES:
            for p in files:
                if p.name.startswith(pre):
                    return "image", p
    return None


def thumbnail(job_dir: Path, outputs: dict[str, str], jobs_dir: Path, size: int = SIZE) -> Path | None:
    """Devuelve la miniatura (la crea si hace falta o si la fuente cambió)."""
    out = job_dir / "thumb.png"
    src = source_for(job_dir, outputs, jobs_dir)
    if src is None or not src[1].exists():
        return None
    if out.exists() and out.stat().st_mtime >= src[1].stat().st_mtime:
        return out
    kind, path = src
    try:
        if kind == "mesh" and path.suffix.lower() == ".vrm":
            import shutil
            import tempfile

            tmp = Path(tempfile.mkdtemp()) / "a.glb"   # un .vrm es un .glb
            shutil.copyfile(path, tmp)
            path = tmp
        img = _mesh_thumb(path, size) if kind == "mesh" else _image_thumb(path, size)
    except Exception:  # noqa: BLE001  (malla rara: probar con la imagen de entrada)
        alt = source_for(job_dir, {}, jobs_dir)
        if not alt:
            return None
        img = _image_thumb(alt[1], size)
    img.save(out)
    return out
