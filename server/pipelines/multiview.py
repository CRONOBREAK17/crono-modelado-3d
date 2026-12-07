"""Imagen→3D con varias vistas del mismo objeto (frente, izquierda, atrás, derecha).

GPU: Hunyuan3D-2mv recibe las vistas directamente (ver gpu_models.hunyuan_shape_mv).
CPU: no hay un modelo multivista que corra en CPU, así que se combinan tres cosas:
  1. TripoSR genera el volumen desde la vista de frente.
  2. Ese volumen se talla con las siluetas de las otras vistas (casco visual): lo que la IA
     inventó por detrás o de lado y no aparece en las fotos se recorta, y lo que falta se
     completa dentro de un margen.
  3. La textura se proyecta desde todas las fotos (cada punto toma el color de la vista que
     lo ve más de frente y sin tapar); lo que ninguna foto ve conserva el color de TripoSR.

Convención de vistas (igual que Hunyuan3D-2mv): "left" es el objeto girado 90° en el sentido
de las agujas del reloj visto desde arriba, "back" 180° y "right" 270°. Como la izquierda y la
derecha son siluetas espejo, el lado se confirma comparando con la forma que predijo TripoSR.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

VIEWS = ("front", "left", "back", "right")
VIEW_LABEL = {"front": "frente", "left": "izquierda", "back": "atrás", "right": "derecha"}
UP = np.array([0.0, 1.0, 0.0])
# Direcciones candidatas de cámara (mirando hacia el objeto), en el espacio final (Y arriba).
AXES = [np.array(v, float) for v in ((0, 0, -1), (1, 0, 0), (0, 0, 1), (-1, 0, 0))]


def rot_y(d: np.ndarray, quarter_turns: int) -> np.ndarray:
    a = np.pi / 2 * quarter_turns
    c, s = np.cos(a), np.sin(a)
    x, y, z = d
    return np.array([x * c + z * s, y, -x * s + z * c]).round(6)


def load_view(rgba_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (máscara bool, RGB float) recortados a la silueta."""
    from PIL import Image

    a = np.asarray(Image.open(rgba_path).convert("RGBA")).astype(np.float32) / 255.0
    mask = a[..., 3] > 0.5
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError(f"No se encontró el objeto en {Path(rgba_path).name} (¿fondo sin quitar?)")
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    return mask[sl], a[sl][..., :3]


# ------------------------------------------------------------------ rejilla
class Grid:
    """Rejilla cúbica de vóxeles en el espacio final (Y arriba)."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray, n: int, pad: float = 1.3):
        size = (hi - lo).max() * pad
        self.pitch = size / n
        center = (lo + hi) / 2
        self.origin = center - size / 2
        self.n = n
        ax = self.origin[None, :] + (np.arange(n)[:, None] + 0.5) * self.pitch
        self.axes = ax.T  # 3 x n

    def points(self) -> np.ndarray:
        x, y, z = np.meshgrid(*self.axes, indexing="ij")
        return np.stack([x, y, z], -1).reshape(-1, 3)

    def to_index(self, p: np.ndarray) -> np.ndarray:
        return (p - self.origin) / self.pitch - 0.5


def _frame(d: np.ndarray):
    """Para mirar en dirección d: eje del arreglo a reducir, y cómo orientar filas/columnas."""
    r = np.cross(d, UP)  # derecha en pantalla
    depth_axis = int(np.argmax(np.abs(d)))
    col_axis = int(np.argmax(np.abs(r)))
    return depth_axis, col_axis, float(np.sign(r[col_axis])), float(np.sign(d[depth_axis]))


def project(occ: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Silueta de la rejilla vista desde d: filas = Y de arriba abajo, columnas = derecha."""
    depth_axis, col_axis, col_sign, _ = _frame(d)
    sil = occ.any(axis=depth_axis)  # 2D con los dos ejes restantes en orden
    rest = [a for a in range(3) if a != depth_axis]
    if rest.index(1) == 0:  # (y, col) -> poner y en filas
        img = sil
    else:
        img = sil.T
    # ahora img[y_index, col_index]; filas de arriba abajo, columnas según la derecha de pantalla
    img = img[::-1]
    if col_sign < 0:
        img = img[:, ::-1]
    return img


def _bbox(m: np.ndarray):
    ys, xs = np.nonzero(m)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


class ViewMap:
    """Relación entre la rejilla (vista desde d) y los píxeles de una foto recortada."""

    def __init__(self, grid: Grid, ref_occ: np.ndarray, d: np.ndarray, mask: np.ndarray, rgb: np.ndarray):
        self.d, self.mask, self.rgb, self.grid = d, mask, rgb, grid
        proj = project(ref_occ, d)
        y0, y1, x0, x1 = _bbox(proj)
        h = y1 - y0
        self.scale = mask.shape[0] / h  # píxeles por celda (se alinea la altura)
        self.row0 = y0
        self.col_center = (x0 + x1) / 2
        self.proj_shape = proj.shape

    def cell_to_pixel(self, rows: np.ndarray, cols: np.ndarray):
        """Filas/columnas (fraccionales) del marco de proyección -> (fila, columna) en la foto."""
        pr = (rows - self.row0) * self.scale
        pc = (cols - self.col_center) * self.scale + self.mask.shape[1] / 2
        return pr, pc

    def hull_2d(self) -> np.ndarray:
        """Silueta de la foto pasada al marco de proyección de la rejilla."""
        n_r, n_c = self.proj_shape
        rr, cc = np.meshgrid(np.arange(n_r) + 0.5, np.arange(n_c) + 0.5, indexing="ij")
        pr, pc = self.cell_to_pixel(rr, cc)
        from scipy import ndimage

        m = ndimage.binary_dilation(self.mask, iterations=2).astype(np.float32)
        val = ndimage.map_coordinates(m, [pr, pc], order=1, mode="constant", cval=0.0)
        return val > 0.5

    def extrude(self) -> np.ndarray:
        """Casco 3D: celdas cuya proyección cae dentro de la silueta."""
        h2 = self.hull_2d()
        depth_axis, col_axis, col_sign, _ = _frame(self.d)
        img = h2
        if col_sign < 0:
            img = img[:, ::-1]
        img = img[::-1]  # vuelve a y ascendente
        rest = [a for a in range(3) if a != depth_axis]
        if rest.index(1) != 0:
            img = img.T
        return np.expand_dims(img, depth_axis).repeat(self.grid.n, axis=depth_axis)

    def point_frame(self, idx: np.ndarray):
        """Índices de rejilla (N x 3, fraccionales) -> filas/columnas del marco de proyección."""
        depth_axis, col_axis, col_sign, _ = _frame(self.d)
        n = self.grid.n
        rows = (n - 1) - idx[:, 1] + 0.5
        cols = idx[:, col_axis] if col_sign > 0 else (n - 1) - idx[:, col_axis]
        return rows, cols + 0.5


def largest_part(occ: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    lab, n = ndimage.label(occ)
    if n <= 1:
        return occ
    sizes = ndimage.sum(occ, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum()) / max(1, float((a | b).sum()))


def choose_directions(grid: Grid, occ: np.ndarray, views: dict) -> dict:
    """Dirección de cámara de cada vista: la del frente por parecido de silueta con TripoSR;
    las demás por convención, confirmando izquierda/derecha con la silueta."""
    def score(d, mask, rgb):
        vm = ViewMap(grid, occ, d, mask, rgb)
        return iou(vm.hull_2d(), project(occ, d))

    fmask, frgb = views["front"]
    d_front = max(AXES, key=lambda d: score(d, fmask, frgb))
    dirs = {"front": d_front}
    turns = {"left": 1, "back": 2, "right": 3}
    for k, (mask, rgb) in views.items():
        if k == "front":
            continue
        d = rot_y(d_front, turns[k])
        if k in ("left", "right"):
            alt = rot_y(d_front, 4 - turns[k])
            if score(alt, mask, rgb) > score(d, mask, rgb) + 0.03:
                d = alt
        dirs[k] = d
    return dirs


def carve(grid: Grid, occ: np.ndarray, maps: dict, grow: float = 0.08) -> np.ndarray:
    """Recorta con todas las siluetas y deja crecer hasta `grow` (fracción del tamaño)."""
    from scipy import ndimage

    hull = np.ones_like(occ)
    for vm in maps.values():
        hull &= vm.extrude()
    r = max(1, int(round(grow * grid.n)))
    near = ndimage.binary_dilation(occ, structure=ndimage.generate_binary_structure(3, 1), iterations=r)
    return ndimage.binary_fill_holes(largest_part(hull & near))  # sin restos sueltos


def surface(grid: Grid, occ: np.ndarray, sigma: float = 1.0):
    """Malla (vértices en el espacio final, caras) del volumen suavizado."""
    from scipy import ndimage
    from skimage import measure

    f = ndimage.gaussian_filter(occ.astype(np.float32), sigma)
    f = np.pad(f, 1)
    verts, faces, _n, _v = measure.marching_cubes(f, level=0.5)
    verts = verts - 1
    world = grid.origin + (verts + 0.5) * grid.pitch
    # La orientación de las caras la corrige quien llama (según el signo del volumen).
    return world, faces, f[1:-1, 1:-1, 1:-1]


def depth_maps(grid: Grid, occ: np.ndarray, maps: dict) -> dict:
    """Para cada vista, la profundidad (p·d) de la superficie más cercana a la cámara por celda."""
    pts_d = {}
    for k, vm in maps.items():
        depth_axis, col_axis, col_sign, dsign = _frame(vm.d)
        coords = grid.axes[depth_axis] * dsign  # p·d a lo largo del eje de profundidad
        big = np.where(occ, np.expand_dims(coords, tuple(a for a in range(3) if a != depth_axis)), np.inf)
        dm = big.min(axis=depth_axis)
        rest = [a for a in range(3) if a != depth_axis]
        img = dm if rest.index(1) == 0 else dm.T
        img = img[::-1]
        if col_sign < 0:
            img = img[:, ::-1]
        pts_d[k] = img
    return pts_d


def project_colors(grid: Grid, field: np.ndarray, occ: np.ndarray, maps: dict, pts: np.ndarray):
    """Color de cada punto (espacio final) desde las fotos. Devuelve (rgb, peso total)."""
    from scipy import ndimage

    idx = grid.to_index(pts)
    g = np.gradient(field)
    normal = -np.stack([ndimage.map_coordinates(gi, idx.T, order=1, mode="nearest") for gi in g], 1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-8
    depths = depth_maps(grid, occ, maps)
    acc = np.zeros((len(pts), 3))
    wsum = np.zeros(len(pts))
    for k, vm in maps.items():
        facing = np.clip(normal @ (-vm.d), 0, 1) ** 3
        rows, cols = vm.point_frame(idx)
        dm = depths[k]
        r_i = np.clip(rows.astype(int), 0, dm.shape[0] - 1)
        c_i = np.clip(cols.astype(int), 0, dm.shape[1] - 1)
        surf = dm[r_i, c_i]
        visible = (pts @ vm.d) <= surf + 2.0 * grid.pitch
        pr, pc = vm.cell_to_pixel(rows, cols)
        inside = ndimage.map_coordinates(vm.mask.astype(np.float32), [pr, pc], order=1, cval=0.0) > 0.5
        w = facing * visible * inside
        if k == "front":
            w = w * 1.2  # la foto principal manda en empates
        col = np.stack([ndimage.map_coordinates(vm.rgb[..., c], [pr, pc], order=1, mode="nearest")
                        for c in range(3)], 1)
        acc += col * w[:, None]
        wsum += w
    rgb = acc / np.maximum(wsum, 1e-6)[:, None]
    return rgb, wsum
