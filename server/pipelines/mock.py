"""Motor simulado: funciona sólo con CPU.

No es IA: genera geometría aproximada para poder probar toda la app
(cola, visor, remesh, rig, exportación) en una máquina sin GPU NVIDIA.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageFilter
from scipy import ndimage

from ..meshio_utils import normalize


def _foreground_mask(img: Image.Image) -> np.ndarray:
    rgba = np.asarray(img.convert("RGBA")).astype(np.float32) / 255.0
    alpha = rgba[..., 3]
    if alpha.min() < 0.99:  # la imagen ya trae transparencia
        return alpha > 0.5
    rgb = rgba[..., :3]
    corners = np.stack([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]])
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb - bg, axis=-1)
    mask = dist > 0.12
    mask = ndimage.binary_opening(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)
    labels, n = ndimage.label(mask)
    if n > 1:  # quedarse con la región más grande
        sizes = ndimage.sum(mask, labels, range(1, n + 1))
        mask = labels == (int(np.argmax(sizes)) + 1)
    return mask


def image_relief(image_path: Path, resolution: int = 160, depth: float = 0.35) -> trimesh.Trimesh:
    """Relieve 'inflado' a partir de la silueta, con la imagen como textura."""
    img = Image.open(image_path).convert("RGBA")
    w, h = img.size
    scale = resolution / max(w, h)
    small = img.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.LANCZOS)
    mask = _foreground_mask(small)
    if mask.sum() < 16:
        mask = np.ones(mask.shape, dtype=bool)

    # Distancia al borde -> perfil redondeado (tipo globo).
    dist = ndimage.distance_transform_edt(mask)
    dist = dist / max(dist.max(), 1e-6)
    height = np.sqrt(np.clip(dist * (2 - dist), 0, 1)) * depth
    height = ndimage.gaussian_filter(height, 1.0) * mask
    # Borde a altura 0: la cara frontal y la trasera se juntan sin hueco.
    height[~ndimage.binary_erosion(mask, iterations=1)] = 0.0

    hh, ww = mask.shape
    ys, xs = np.mgrid[0:hh, 0:ww]
    aspect = ww / hh
    X = (xs / (ww - 1) - 0.5) * aspect
    Y = 1.0 - ys / (hh - 1)
    U = xs / (ww - 1)
    V = 1.0 - ys / (hh - 1)

    idx = -np.ones((hh, ww), dtype=np.int64)
    idx[mask] = np.arange(mask.sum())
    n = int(mask.sum())
    front = np.column_stack([X[mask], Y[mask], height[mask]])
    back = np.column_stack([X[mask], Y[mask], -height[mask]])
    verts = np.vstack([front, back])
    uv = np.vstack([np.column_stack([U[mask], V[mask]])] * 2)

    faces = []
    a = idx[:-1, :-1]
    b = idx[:-1, 1:]
    c = idx[1:, :-1]
    d = idx[1:, 1:]
    quad = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    a, b, c, d = a[quad], b[quad], c[quad], d[quad]
    faces.append(np.column_stack([a, c, b]))
    faces.append(np.column_stack([b, c, d]))
    faces.append(np.column_stack([a, b, c]) + n)
    faces.append(np.column_stack([b, d, c]) + n)
    faces = np.vstack(faces)

    tex = img.copy()
    tex.thumbnail((1024, 1024))
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=0.8, doubleSided=True
    )
    mesh = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=material),
        process=False,
    )
    mesh.remove_unreferenced_vertices()
    return normalize(mesh)


_SHAPES = {
    "esfera": lambda: trimesh.creation.icosphere(subdivisions=4, radius=0.5),
    "sphere": lambda: trimesh.creation.icosphere(subdivisions=4, radius=0.5),
    "pelota": lambda: trimesh.creation.icosphere(subdivisions=4, radius=0.5),
    "cubo": lambda: trimesh.creation.box(extents=(1, 1, 1)),
    "caja": lambda: trimesh.creation.box(extents=(1, 0.7, 0.8)),
    "cofre": lambda: trimesh.creation.box(extents=(1, 0.7, 0.6)),
    "box": lambda: trimesh.creation.box(extents=(1, 1, 1)),
    "barril": lambda: trimesh.creation.cylinder(radius=0.4, height=1.0, sections=48),
    "cilindro": lambda: trimesh.creation.cylinder(radius=0.4, height=1.0, sections=48),
    "columna": lambda: trimesh.creation.cylinder(radius=0.2, height=2.0, sections=32),
    "cono": lambda: trimesh.creation.cone(radius=0.5, height=1.0, sections=48),
    "arbol": lambda: trimesh.creation.cone(radius=0.6, height=1.5, sections=24),
    "dona": lambda: trimesh.creation.torus(major_radius=0.5, minor_radius=0.18),
    "anillo": lambda: trimesh.creation.torus(major_radius=0.5, minor_radius=0.08),
    "capsula": lambda: trimesh.creation.capsule(height=1.0, radius=0.3),
    "personaje": lambda: trimesh.creation.capsule(height=1.4, radius=0.25),
}

_COLORS = {
    "rojo": (200, 40, 40), "azul": (40, 80, 200), "verde": (40, 160, 60),
    "amarillo": (230, 200, 40), "negro": (30, 30, 30), "blanco": (235, 235, 235),
    "madera": (130, 85, 45), "dorado": (212, 175, 55), "gris": (128, 128, 128),
    "morado": (120, 50, 160), "naranja": (230, 120, 30),
}


def text_primitive(prompt: str) -> trimesh.Trimesh:
    words = re.findall(r"\w+", prompt.lower())
    builder = next((_SHAPES[w] for w in words if w in _SHAPES), _SHAPES["capsula"])
    color = next((_COLORS[w] for w in words if w in _COLORS), (180, 180, 190))
    mesh = builder()
    material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[c / 255 for c in color] + [1.0], metallicFactor=0.0, roughnessFactor=0.7
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=material)
    return normalize(mesh)


def fake_texture(mesh: trimesh.Trimesh, image_path: Path | None) -> trimesh.Trimesh:
    """Proyección planar frontal de la imagen de referencia (sólo para pruebas)."""
    mesh = mesh.copy()
    if image_path is None:
        return mesh
    img = Image.open(image_path).convert("RGB").filter(ImageFilter.SMOOTH)
    img.thumbnail((1024, 1024))
    bmin, bmax = mesh.bounds
    size = np.maximum(bmax - bmin, 1e-6)
    uv = np.column_stack([
        (mesh.vertices[:, 0] - bmin[0]) / size[0],
        (mesh.vertices[:, 1] - bmin[1]) / size[1],
    ])
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=img, roughnessFactor=0.8)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return mesh
