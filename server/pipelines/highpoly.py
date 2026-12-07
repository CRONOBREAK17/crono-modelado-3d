"""Low poly → High poly, y horneado del detalle de vuelta al low poly.

Dos formas de subir de detalle:
  * "detail" (sin GPU): subdivide la malla (conserva UV y textura), suaviza opcionalmente
    y desplaza los vértices con el relieve que se saca de la textura.
  * "ai" (GPU): vuelve a generar la forma con Hunyuan3D a más resolución (octree 384/512)
    desde la imagen de referencia original, y la retexturiza.

Horneado (opcional): proyecta el high poly sobre las UV del low poly y genera
  - normal map en espacio tangente (OpenGL, +Y), y
  - mapa de desplazamiento (PNG 16 bits, 0.5 = superficie del low poly),
así el modelo ligero del juego se ve con el detalle del pesado.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from .. import config
from ..meshio_utils import load_mesh
from .texture_up import pad_islands

MAX_FACES = 2_000_000


# ------------------------------------------------------------------ utilidades
def weld(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Une vértices repetidos en la misma posición (costuras de UV). Devuelve (únicos, índice)."""
    span = float(np.ptp(vertices, axis=0).max()) or 1.0
    q = np.round(vertices / (span * 1e-6)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return vertices[first], inv.reshape(-1)


def welded_normals(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normales suaves sin cortes en las costuras de UV."""
    wv, inv = weld(vertices)
    wm = trimesh.Trimesh(wv, inv[faces], process=False)
    return wm.vertex_normals[inv], wv, inv


def _uv_and_material(mesh: trimesh.Trimesh):
    vis = mesh.visual
    if isinstance(vis, trimesh.visual.TextureVisuals) and vis.uv is not None and len(vis.uv) == len(mesh.vertices):
        return np.asarray(vis.uv, dtype=np.float64), vis.material
    return None, None


def _base_image(material) -> Image.Image | None:
    if material is None:
        return None
    img = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
    return img.convert("RGB") if img is not None else None


def sample(img_arr: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Lee una imagen (H, W) en coordenadas UV (v hacia arriba), con interpolación bilineal."""
    h, w = img_arr.shape[:2]
    x = (uv[:, 0] % 1.0) * (w - 1)
    y = (1.0 - uv[:, 1] % 1.0) * (h - 1)
    return ndimage.map_coordinates(img_arr, [y, x], order=1, mode="wrap")


def height_from_texture(img: Image.Image) -> np.ndarray:
    """Relieve estimado: detalle fino de la luminancia (claro = sale, oscuro = entra)."""
    g = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    scale = max(g.shape) / 2048.0
    detail = g - ndimage.gaussian_filter(g, sigma=10 * scale)
    detail = ndimage.gaussian_filter(detail, sigma=0.7 * scale)
    m = float(np.percentile(np.abs(detail), 99)) or 1.0
    return np.clip(detail / m, -1.0, 1.0)


# --------------------------------------------------------- modo "detail" (CPU)
def subdivide_detail(mesh: trimesh.Trimesh, target_faces: int, smooth: float, detail: float,
                     progress=lambda f, m: None) -> tuple[trimesh.Trimesh, int]:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    uv, material = _uv_and_material(mesh)
    target_faces = int(min(max(target_faces, len(f)), MAX_FACES))
    levels = 0
    while len(f) * 4 ** (levels + 1) <= target_faces * 1.6 and levels < 5:
        levels += 1
    if levels == 0 and len(f) < target_faces:
        levels = 1
    for i in range(levels):
        progress(0.1 + 0.3 * i / max(levels, 1), f"Subdividiendo (nivel {i + 1} de {levels})")
        if uv is not None:
            v, f, attrs = trimesh.remesh.subdivide(v, f, vertex_attributes={"uv": uv})
            uv = attrs["uv"]
        else:
            v, f = trimesh.remesh.subdivide(v, f)

    if smooth > 0:
        progress(0.45, "Suavizando la forma")
        wv, inv = weld(v)
        wm = trimesh.Trimesh(wv, inv[f], process=False)
        trimesh.smoothing.filter_taubin(wm, lamb=0.5, nu=-0.53, iterations=max(1, round(smooth * 12)))
        v = np.asarray(wm.vertices)[inv]

    base = _base_image(material)
    if detail > 0 and uv is not None and base is not None:
        progress(0.6, "Esculpiendo el detalle de la textura")
        normals, wv, inv = welded_normals(v, f)
        h = sample(height_from_texture(base), uv)
        # Promedio por vértice soldado: así la malla no se abre en las costuras de UV.
        hw = np.bincount(inv, weights=h, minlength=len(wv)) / np.maximum(np.bincount(inv, minlength=len(wv)), 1)
        diag = float(np.linalg.norm(np.ptp(v, axis=0)))
        v = v + normals * (hw[inv] * detail * diag * 0.004)[:, None]

    out = trimesh.Trimesh(v, f, process=False)
    if uv is not None:
        out.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return out, levels


# -------------------------------------------------------------------- horneado
def tangent_frames(v: np.ndarray, f: np.ndarray, uv: np.ndarray, n: np.ndarray):
    """Tangente y bitangente por vértice desde las UV (convención OpenGL)."""
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    w0, w1, w2 = uv[f[:, 0]], uv[f[:, 1]], uv[f[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    d1, d2 = w1 - w0, w2 - w0
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(det) > 1e-12, 1.0 / np.where(det == 0, 1, det), 0.0)[:, None]
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
    b = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    T = np.zeros_like(v)
    B = np.zeros_like(v)
    for k in range(3):
        np.add.at(T, f[:, k], t)
        np.add.at(B, f[:, k], b)
    T = T - n * np.sum(n * T, axis=1, keepdims=True)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    sign = np.sign(np.sum(np.cross(n, T) * B, axis=1, keepdims=True))
    sign[sign == 0] = 1
    B = np.cross(n, T) * sign
    return T, B


def rasterize_uv(f: np.ndarray, uv: np.ndarray, res: int, progress=lambda f, m: None):
    """Para cada texel: qué cara del low poly lo cubre y sus coordenadas baricéntricas."""
    px = np.empty_like(uv)
    px[:, 0] = (uv[:, 0] % 1.0) * res - 0.5
    px[:, 1] = (1.0 - uv[:, 1] % 1.0) * res - 0.5
    fid = np.full((res, res), -1, dtype=np.int32)
    bary = np.zeros((res, res, 3), dtype=np.float32)
    tri = px[f]  # (F, 3, 2)
    lo = np.clip(np.floor(tri.min(axis=1)).astype(int), 0, res - 1)
    hi = np.clip(np.ceil(tri.max(axis=1)).astype(int), 0, res - 1)
    step = max(1, len(f) // 20)
    for i in range(len(f)):
        if i % step == 0:
            progress(i / len(f), "Proyectando las UV del low poly")
        (x0, y0), (x1, y1) = lo[i], hi[i]
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        a, b, c = tri[i]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        l0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
        l1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not inside.any():
            continue
        yy, xx = ys[inside], xs[inside]
        fid[yy, xx] = i
        bary[yy, xx] = np.stack([l0[inside], l1[inside], l2[inside]], axis=1)
    return fid, bary


def bake(low: trimesh.Trimesh, high: trimesh.Trimesh, res: int, progress=lambda f, m: None):
    """Normal map (espacio tangente, OpenGL) y desplazamiento del high poly en las UV del low."""
    uv, _ = _uv_and_material(low)
    if uv is None:
        raise ValueError("El low poly no tiene UV: no se puede hornear. Texturízalo primero (crea las UV).")
    lv = np.asarray(low.vertices, dtype=np.float64)
    lf = np.asarray(low.faces, dtype=np.int64)
    ln, _, _ = welded_normals(lv, lf)
    T, B = tangent_frames(lv, lf, uv, ln)

    fid, bary = rasterize_uv(lf, uv, res, lambda x, m: progress(0.1 + 0.4 * x, m))
    mask = fid >= 0
    idx = fid[mask]
    w = bary[mask][:, :, None]  # (N, 3, 1)
    tri = lf[idx]

    def interp(attr):
        return np.sum(attr[tri] * w, axis=1)

    p = interp(lv)
    n = interp(ln)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    t = interp(T)
    b = interp(B)

    progress(0.55, "Buscando el detalle en el high poly")
    hv = np.asarray(high.vertices, dtype=np.float64)
    hn, hw, hinv = welded_normals(hv, np.asarray(high.faces, dtype=np.int64))
    hnw = np.zeros_like(hw)
    np.add.at(hnw, hinv, hn)
    hnw /= np.maximum(np.linalg.norm(hnw, axis=1, keepdims=True), 1e-12)
    tree = cKDTree(hw)
    dist, nb = tree.query(p, k=4, workers=-1)
    wk = 1.0 / np.maximum(dist, 1e-9)
    wk /= wk.sum(axis=1, keepdims=True)
    hp = np.sum(hw[nb] * wk[:, :, None], axis=1)
    hnn = np.sum(hnw[nb] * wk[:, :, None], axis=1)
    hnn /= np.maximum(np.linalg.norm(hnn, axis=1, keepdims=True), 1e-12)

    progress(0.8, "Generando normal map y desplazamiento")
    ts = np.stack([np.sum(hnn * t, 1), np.sum(hnn * b, 1), np.sum(hnn * n, 1)], axis=1)
    ts /= np.maximum(np.linalg.norm(ts, axis=1, keepdims=True), 1e-12)
    nrm = np.zeros((res, res, 3), dtype=np.float32)
    nrm[..., 2] = 1.0
    nrm[mask] = ts
    nrm_img = Image.fromarray(((nrm * 0.5 + 0.5) * 255).round().astype(np.uint8), "RGB")

    d = np.sum((hp - p) * n, axis=1)
    span = float(np.percentile(np.abs(d), 99.5)) or 1e-6
    disp = np.full((res, res), 0.5, dtype=np.float32)
    disp[mask] = np.clip(0.5 + 0.5 * d / span, 0, 1)
    disp_img = Image.fromarray((disp * 65535).round().astype(np.uint16))

    # Rellenar fuera de las islas para que no se vean costuras con mipmaps.
    nrm_img = pad_islands(nrm_img, mask)
    disp_arr = np.asarray(disp_img).astype(np.uint16)
    if not mask.all() and mask.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
        disp_arr = disp_arr[iy, ix]
    disp_img = Image.fromarray(disp_arr.astype(np.uint16))
    return nrm_img, disp_img, span, float(mask.mean())


# ------------------------------------------------------------- imagen original
def find_reference_image(source: str | None, depth: int = 0) -> Path | None:
    """Sigue la cadena de trabajos hasta encontrar la imagen con la que se generó el modelo."""
    if not source or depth > 6:
        return None
    job_id = str(source).partition("/")[0]
    meta = config.JOBS_DIR / job_id / "job.json"
    if not meta.exists():
        return None
    job = json.loads(meta.read_text(encoding="utf-8"))
    outs = job.get("outputs", {})
    if outs.get("image"):
        return config.JOBS_DIR / outs["image"]
    params = job.get("params", {})
    for key in ("input", "image"):
        name = params.get(key)
        if job.get("kind") in ("image_to_3d", "texture") and name and Path(name).suffix.lower() in (
                ".png", ".jpg", ".jpeg", ".webp"):
            p = config.JOBS_DIR / job_id / name
            if p.exists():
                return p
    return find_reference_image(params.get("source"), depth + 1)


def faces_for(target: str | int, base: int) -> int:
    presets = {"x4": base * 4, "x16": base * 16, "200k": 200_000, "500k": 500_000, "1m": 1_000_000}
    if isinstance(target, str) and target.lower() in presets:
        return presets[target.lower()]
    return int(target)
