"""Separar un personaje en sus partes: cabeza, pelo, casco, torso, brazos, manos, piernas, pies,
mochila y lo que sobre (armas, capas…). Funciona en CPU y en GPU.

Cómo lo hace:
  1. Mira el modelo desde 12 ángulos. Cada vista se "pinta" con puntos de la superficie (con su color
     de textura) y un z-buffer, así se sabe exactamente qué cara se ve en cada píxel; no hace falta Blender.
  2. Un modelo de análisis de personas (SCHP entrenado con ATR, licencia MIT, ONNX: CPU o CUDA)
     marca en cada vista sombrero, pelo, gafas, cara, ropa de arriba, pantalón, falda, brazos,
     piernas, zapatos, bolso…
  3. Cada cara del modelo recibe los votos de todas las vistas donde se ve; las que nunca se ven
     (axilas, entrepierna) toman la etiqueta de sus vecinas, y las etiquetas se suavizan.
  4. La geometría completa lo que la ropa tapa: las mangas cuentan como brazo (lo que sale a los
     lados del tronco), izquierda/derecha se decide por el lado del cuerpo y la mano se corta en la
     muñeca (lo más angosto del final del brazo).
  5. Opcional: tapa los huecos que deja cada corte para que cada pieza quede cerrada.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from .. import config

MODEL_FILE = Path("parsing") / "resnet-atr.onnx"
POSE_FILE = Path("pose") / "dw-ll_ucoco_384.onnx"
ATR = ["fondo", "sombrero", "pelo", "gafas", "ropa_sup", "falda", "pantalon", "vestido", "cinturon",
       "zapato_i", "zapato_d", "cara", "pierna_i", "pierna_d", "brazo_i", "brazo_d", "bolso", "bufanda"]
# Clase de ATR -> parte (sin lado todavía)
GROUP = {0: "otros", 1: "casco", 2: "pelo", 3: "gafas", 4: "torso", 5: "falda", 6: "pierna", 7: "torso",
         8: "torso", 9: "pie", 10: "pie", 11: "cabeza", 12: "pierna", 13: "pierna", 14: "brazo", 15: "brazo",
         16: "mochila", 17: "torso"}
PARTS = ["cabeza", "pelo", "casco", "gafas", "torso", "brazo", "pierna", "pie", "falda", "mochila", "otros"]
SIDED = {"brazo", "mano", "pierna", "pie"}
NAMES = {
    "cabeza": "Cabeza", "pelo": "Pelo", "casco": "Casco o sombrero", "gafas": "Gafas", "torso": "Torso",
    "falda": "Falda", "mochila": "Mochila o bolso", "otros": "Otros (armas, capa…)",
    "brazo_izq": "Brazo izquierdo", "brazo_der": "Brazo derecho", "mano_izq": "Mano izquierda",
    "mano_der": "Mano derecha", "pierna_izq": "Pierna izquierda", "pierna_der": "Pierna derecha",
    "pie_izq": "Pie izquierdo", "pie_der": "Pie derecho",
}
ORDER = ["cabeza", "pelo", "casco", "gafas", "torso", "brazo_izq", "mano_izq", "brazo_der", "mano_der",
         "pierna_izq", "pie_izq", "pierna_der", "pie_der", "falda", "mochila", "otros"]
COLORS = {"cabeza": (240, 190, 150), "pelo": (120, 70, 40), "casco": (170, 170, 190), "gafas": (40, 40, 40),
          "torso": (80, 140, 230), "brazo_izq": (240, 120, 60), "brazo_der": (250, 200, 60),
          "mano_izq": (230, 80, 80), "mano_der": (240, 120, 180), "pierna_izq": (90, 200, 120),
          "pierna_der": (60, 170, 160), "pie_izq": (150, 110, 230), "pie_der": (110, 80, 180),
          "falda": (200, 120, 220), "mochila": (150, 110, 60), "otros": (150, 150, 150)}


def model_path() -> Path:
    return config.MODELS_DIR / MODEL_FILE


def ready() -> bool:
    return model_path().exists()


# ------------------------------------------------------------ modelo 2D
class Parser:
    """SCHP (ResNet-101, ATR) en ONNX. Usa CUDA si onnxruntime la tiene; si no, la CPU."""
    SIZE = 512
    MEAN = np.array([0.406, 0.456, 0.485], np.float32)  # BGR
    STD = np.array([0.225, 0.224, 0.229], np.float32)

    def __init__(self, use_gpu: bool = True):
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Falta onnxruntime: instala el motor de IA (GPU o CPU) desde Requisitos.") from exc
        if not ready():
            raise RuntimeError("Falta el modelo «Partes de personaje (análisis de cuerpo)»: descárgalo en Requisitos.")
        provs = [p for p in ("CUDAExecutionProvider",) if use_gpu and p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(model_path()), providers=provs + ["CPUExecutionProvider"])
        self.device = "GPU" if provs else "CPU"
        self.input = self.sess.get_inputs()[0].name

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """rgb (S,S,3) uint8 -> (etiqueta, confianza) por píxel, a la resolución de salida del modelo."""
        x = (rgb[..., ::-1].astype(np.float32) / 255.0 - self.MEAN) / self.STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        outs = self.sess.run(None, {self.input: x})
        logits = outs[1] if len(outs) > 1 else outs[0]  # "fusion"
        logits = logits[0]
        e = np.exp(logits - logits.max(0, keepdims=True))
        prob = e / e.sum(0, keepdims=True)
        return prob.argmax(0), prob.max(0)


# ------------------------------------------------------------- vistas
def _surface_samples(mesh: trimesh.Trimesh, count: int, seed: int = 0):
    """Puntos sobre la superficie con su cara y su color (textura o color de vértice)."""
    pts, face = trimesh.sample.sample_surface(mesh, count, seed=seed)
    col = np.full((len(pts), 3), 180, np.uint8)
    vis = mesh.visual
    try:
        tri = mesh.triangles[face]
        bary = trimesh.triangles.points_to_barycentric(tri, pts)
        if isinstance(vis, trimesh.visual.TextureVisuals) and vis.uv is not None and len(vis.uv):
            img = getattr(vis.material, "baseColorTexture", None) or getattr(vis.material, "image", None)
            if img is not None:
                arr = np.asarray(img.convert("RGB"))
                uv = (vis.uv[mesh.faces[face]] * bary[:, :, None]).sum(1) % 1.0
                h, w = arr.shape[:2]
                col = arr[((1 - uv[:, 1]) * (h - 1)).astype(int), (uv[:, 0] * (w - 1)).astype(int)]
            else:
                f = np.asarray(getattr(vis.material, "baseColorFactor", (180, 180, 180, 255)))[:3]
                col[:] = f if f.max() > 1 else (f * 255).astype(np.uint8)
        elif isinstance(vis, trimesh.visual.ColorVisuals) and vis.kind == "vertex":
            vc = vis.vertex_colors[:, :3].astype(np.float32)
            col = (vc[mesh.faces[face]] * bary[:, :, None]).sum(1).clip(0, 255).astype(np.uint8)
        elif isinstance(vis, trimesh.visual.ColorVisuals) and vis.kind == "face":
            col = vis.face_colors[face, :3]
    except Exception:  # noqa: BLE001  (sin color: gris)
        pass
    return pts, face, col


def _frame(az: float, el: float):
    """Cámara ortográfica: dirección de vista d (cámara -> modelo), derecha r y arriba u. Y es arriba."""
    a, e = np.radians(az), np.radians(el)
    pos = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])  # cámara en +Z con az=0
    d = -pos
    r = np.cross(d, [0.0, 1.0, 0.0])
    r = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-6 else np.array([1.0, 0, 0])
    u = np.cross(r, d)
    return d, r, u


def _render(pts, col, center, radius, az, el, size):
    """Proyecta los puntos con z-buffer. Devuelve la imagen, los píxeles y qué puntos se ven."""
    from scipy import ndimage

    d, r, u = _frame(az, el)
    q = pts - center
    x = ((q @ r) / radius * 0.92 + 1) * 0.5 * (size - 1)
    y = (1 - ((q @ u) / radius * 0.92 + 1) * 0.5) * (size - 1)
    z = q @ d
    px = np.clip(np.round(x).astype(int), 0, size - 1)
    py = np.clip(np.round(y).astype(int), 0, size - 1)
    pix = py * size + px
    zbuf = np.full(size * size, np.inf)
    np.minimum.at(zbuf, pix, z)
    visible = z <= zbuf[pix] + radius * 0.012
    img = np.full((size * size, 3), 255, np.uint8)
    order = np.argsort(-z)  # los más cercanos se escriben al final y ganan
    img[pix[order]] = col[order]
    img = img.reshape(size, size, 3)
    # Rellenar los huecos entre puntos dentro de la silueta.
    mask = np.isfinite(zbuf).reshape(size, size)
    inside = ndimage.binary_closing(mask, iterations=2) & ~mask
    if inside.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
        img[inside] = img[iy[inside], ix[inside]]
    return img, px, py, visible, mask, zbuf.reshape(size, size)


VIEWS = [(az, 0) for az in range(0, 360, 45)] + [(0, 35), (90, 35), (180, 35), (270, 35)]


# --------------------------------------------------------- etiquetado
def _topology(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Misma malla con los vértices unidos por posición (las costuras de UV no cortan la vecindad)."""
    t = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True, validate=False)
    if len(t.faces) != len(mesh.faces):
        raise RuntimeError("No pude preparar la malla para separarla.")
    return t


def _adjacency(topo: trimesh.Trimesh):
    import scipy.sparse as sp

    adj = topo.face_adjacency
    n = len(topo.faces)
    return sp.coo_matrix((np.ones(2 * len(adj)), (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                         shape=(n, n)).tocsr()


def _fill_and_smooth(A, votes: np.ndarray, iters: int = 4) -> np.ndarray:
    """Caras sin votos toman los de sus vecinas; luego se suaviza un poco."""
    P = votes / np.maximum(votes.sum(1, keepdims=True), 1e-9)
    known = votes.sum(1) > 0
    for _ in range(200):
        if known.all():
            break
        S = A @ P
        new = (~known) & (S.sum(1) > 0)
        if not new.any():
            break
        P[new] = S[new] / S[new].sum(1, keepdims=True)
        known |= new
    deg = np.asarray(A.sum(1)).ravel()[:, None] + 1e-9
    for _ in range(iters):
        P = 0.5 * P + 0.5 * (A @ P) / deg
    return P


def _clean(topo, A, labels: np.ndarray, area: np.ndarray, min_share: float = 0.003) -> np.ndarray:
    """Islas pequeñas de una etiqueta pasan a la etiqueta vecina que más las rodea."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    total = area.sum()
    adj = topo.face_adjacency
    n = len(labels)
    for _ in range(6):
        same = labels[adj[:, 0]] == labels[adj[:, 1]]
        a = adj[same]
        G = sp.coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n))
        nc, comp = connected_components(G, directed=False)
        carea = np.bincount(comp, weights=area, minlength=nc)
        big = {}
        for c in np.argsort(-carea):
            big.setdefault(labels[np.argmax(comp == c)], c)
        small = [c for c in range(nc) if carea[c] < min_share * total and big.get(labels[np.argmax(comp == c)]) != c
                 or carea[c] < min_share * total * 0.25]
        changed = False
        for c in small:
            faces = np.nonzero(comp == c)[0]
            nb = A[faces].indices
            nb = nb[comp[nb] != c]
            if not len(nb):
                continue
            target = np.bincount(labels[nb], minlength=labels.max() + 1).argmax()
            if target != labels[faces[0]]:
                labels[faces] = target
                changed = True
        if not changed:
            break
    return labels


def _split_arms(A, cent, labels, idx, area, H):
    """Lo que sale a los lados del tronco es brazo (aunque el modelo de ropa lo marque como torso).

    Corta el cuerpo en rebanadas horizontales y mira las piezas sueltas de cada rebanada (siguiendo la
    malla): bajo la axila los brazos son anillos aparte del tronco. Con el ancho del tronco medido ahí,
    lo que sobresale más arriba (hombros, hombreras) también es brazo.
    cent: centros de cara en el marco del cuerpo (x lateral, y arriba, z fondo), y desde el suelo."""
    from scipy.sparse.csgraph import connected_components

    torso, brazo = idx["torso"], idx["brazo"]
    sel = np.nonzero((labels == torso) | (labels == brazo))[0]
    if len(sel) < 50:
        return labels
    x, y = cent[sel, 0], cent[sel, 1]
    is_arm = labels[sel] == brazo
    half = []
    step = 0.012 * H
    bins = np.floor(y / step).astype(int)
    for b in np.unique(bins):
        m = np.nonzero(np.abs(bins - b) <= 0)[0]
        if len(m) < 8 or (b + 0.5) * step < 0.3 * H:
            continue
        sub = A[sel[m]][:, sel[m]]
        nc, comp = connected_components(sub, directed=False)
        if nc == 1:
            if 0.45 * H < (b + 0.5) * step < 0.72 * H:
                half.append((False, np.abs(x[m]).max()))
            continue
        ca = np.bincount(comp, weights=area[sel[m]], minlength=nc)
        cx = np.array([np.mean(x[m][comp == k]) for k in range(nc)])
        # tronco: la pieza grande más cercana al centro
        big = ca >= 0.15 * ca.max()
        mid = int(np.argmin(np.where(big, np.abs(cx), np.inf)))
        tw = np.abs(x[m][comp == mid]).max()
        for k in range(nc):
            if k != mid and big[k] and abs(cx[k]) > 0.5 * tw:
                is_arm[m[comp == k]] = True
        if 0.45 * H < (b + 0.5) * step < 0.72 * H:
            half.append((bool(big.sum() > 1), tw))
    if half:
        # Ancho del tronco: donde los brazos ya van aparte; si no, lo más angosto del pecho.
        gapped = [h for g_, h in half if g_]
        w = float(np.median(gapped)) if len(gapped) >= 3 else float(np.percentile([h for _, h in half], 30))
        # Hombros y brazos pegados: más allá del ancho del tronco, por encima de la cadera.
        is_arm |= (np.abs(x) > 1.1 * w) & (y > 0.45 * H)
    labels = labels.copy()
    labels[sel[is_arm]] = brazo
    labels[sel[~is_arm]] = torso
    return labels


def _hand_cut(cent, faces_idx, torso_center, H):
    """Índices (dentro de faces_idx) que son mano: del final del brazo, a partir de la muñeca."""
    P = cent[faces_idx]
    if len(P) < 30:
        return np.zeros(len(P), bool)
    mu = P.mean(0)
    _, _, vt = np.linalg.svd(P - mu, full_matrices=False)
    ax = vt[0]
    t = (P - mu) @ ax
    if abs(((P[np.argmax(t)] - torso_center) @ ax)) < abs(((P[np.argmin(t)] - torso_center) @ ax)):
        ax, t = -ax, -t  # que t crezca hacia la punta (lejos del tronco)
    if np.linalg.norm(P[np.argmax(t)] - torso_center) < np.linalg.norm(P[np.argmin(t)] - torso_center):
        ax, t = -ax, -t
    t0, t1 = t.min(), t.max()
    L = t1 - t0
    if L < 1e-6:
        return np.zeros(len(P), bool)
    radial = np.linalg.norm((P - mu) - np.outer(t, ax), axis=1)
    nb = 24
    b = np.clip(((t - t0) / L * nb).astype(int), 0, nb - 1)
    med = np.array([np.median(radial[b == i]) if (b == i).sum() >= 3 else np.inf for i in range(nb)])
    lo, hi = int(nb * 0.55), int(nb * 0.88)
    wrist_bin = lo + int(np.argmin(med[lo:hi])) if np.isfinite(med[lo:hi]).any() else None
    cut = t0 + (wrist_bin + 0.5) / nb * L if wrist_bin is not None else t1 - 0.1 * H
    frac = (t1 - cut) / L
    if not 0.1 <= frac <= 0.42:  # muñeca dudosa: largo típico de una mano
        cut = t1 - min(0.11 * H, 0.35 * L)
    return t > cut


def _front(topo, atr_lab, az_w, face_px, lo, center, H) -> int:
    """¿Cuál de las dos vistas anchas es el frente? Las puntas de los pies apuntan hacia delante;
    si no hay pies claros, gana la vista donde se ve más cara."""
    d, _, _ = _frame(az_w, 0)
    c = topo.triangles_center
    depth = (c - center) @ d  # positivo = lejos de la cámara de az_w
    hgt = c[:, 1] - lo[1]
    feet = np.isin(atr_lab, [ATR.index("zapato_i"), ATR.index("zapato_d")]) & (hgt < 0.12 * H)
    if feet.sum() < 20:
        feet = hgt < 0.04 * H
    ankle = (hgt > 0.06 * H) & (hgt < 0.16 * H)
    back = (az_w + 180) % 360
    if feet.sum() >= 20 and ankle.sum() >= 20:
        off = np.median(depth[feet]) - np.median(depth[ankle])
        if abs(off) > 0.01 * H:
            return back if off > 0 else az_w  # pies hacia la cámara = esa vista es el frente
    return az_w if face_px.get(az_w, 0) >= face_px.get(back, 0) else back


def cent_of(topo, center, lo, d, r):
    """Centros de cara en el marco del cuerpo: x lateral (+ = izquierda del personaje), y desde el suelo, z fondo."""
    c = topo.triangles_center
    return np.c_[(c - center) @ r, c[:, 1] - lo[1], (c - center) @ d]


# ------------------------------------------------------------ esqueleto
class Pose:
    """DWPose (RTMPose whole-body, 133 puntos, Apache-2.0) en ONNX: cuerpo, pies y manos."""
    W, Hh = 288, 384
    MEAN = np.array([123.675, 116.28, 103.53], np.float32)
    STD = np.array([58.395, 57.12, 57.375], np.float32)

    def __init__(self, use_gpu: bool = True):
        import onnxruntime as ort  # type: ignore

        path = config.MODELS_DIR / POSE_FILE
        if not path.exists():
            raise FileNotFoundError(path)
        provs = [p for p in ("CUDAExecutionProvider",) if use_gpu and p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(path), providers=provs + ["CPUExecutionProvider"])

    def __call__(self, img: np.ndarray, mask: np.ndarray):
        """Puntos (133, 2) en píxeles de img y su confianza (133,)."""
        from PIL import Image

        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bw, bh = (x1 - x0) * 1.25, (y1 - y0) * 1.25
        if bw / bh > self.W / self.Hh:
            bh = bw * self.Hh / self.W
        else:
            bw = bh * self.W / self.Hh
        box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
        crop = Image.fromarray(img).crop(tuple(int(round(v)) for v in box)).resize((self.W, self.Hh), Image.BILINEAR)
        x = (np.asarray(crop, np.float32) - self.MEAN) / self.STD
        sx, sy = self.sess.run(None, {self.sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})
        kx = sx[0].argmax(1) / (sx.shape[2] / self.W)
        ky = sy[0].argmax(1) / (sy.shape[2] / self.Hh)
        conf = np.minimum(sx[0].max(1), sy[0].max(1))
        k = np.c_[box[0] + kx * bw / self.W, box[1] + ky * bh / self.Hh]
        return k, conf


# Índices COCO-WholeBody
KP = dict(nose=0, l_eye=1, r_eye=2, l_ear=3, r_ear=4, l_sh=5, r_sh=6, l_el=7, r_el=8, l_wr=9, r_wr=10,
          l_hip=11, r_hip=12, l_kn=13, r_kn=14, l_an=15, r_an=16, l_toe=17, l_toe2=18, l_heel=19,
          r_toe=20, r_toe2=21, r_heel=22)
L_HAND, R_HAND = range(91, 112), range(112, 133)


def keypoints_3d(pose: Pose, views0: dict, az_front: int, center, radius: float, size: int):
    """Puntos del esqueleto en el marco del cuerpo (x lateral, y desde el centro, z fondo) o None.

    x e y salen de la vista de frente; la profundidad es el medio entre la superficie de delante
    (z-buffer de frente) y la de atrás (z-buffer de la vista opuesta)."""
    img, zf, mask = views0[az_front]
    k, conf = pose(img, mask)
    need = [KP[n] for n in ("l_sh", "r_sh", "l_hip", "r_hip")]
    if conf[need].min() < 0.3:
        return None
    _, zb, _ = views0[(az_front + 180) % 360]

    def depth(px, py):
        xi, yi = int(np.clip(round(px), 0, size - 1)), int(np.clip(round(py), 0, size - 1))
        win = np.s_[max(0, yi - 4):yi + 5, max(0, xi - 4):xi + 5]
        f = zf[win][np.isfinite(zf[win])]
        b = zb[:, ::-1][win]  # la vista de atrás está espejada en x
        b = b[np.isfinite(b)]
        if len(f) and len(b):
            return (f.min() - b.min()) / 2  # zb mide hacia el otro lado
        return f.min() if len(f) else 0.0

    s = radius / 0.92
    X = (2 * k[:, 0] / (size - 1) - 1) * s
    Y = (1 - 2 * k[:, 1] / (size - 1)) * s
    Z = np.array([depth(*p) for p in k])
    pts = np.c_[X, Y, Z]
    # La izquierda del personaje es +x (derecha de la imagen de frente); si el modelo de pose ve el
    # personaje "al revés", se intercambian los lados.
    if pts[KP["l_sh"], 0] < pts[KP["r_sh"], 0]:
        swap = list(range(133))
        for a, b in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
            swap[a], swap[b] = b, a
        swap[91:112], swap[112:133] = list(R_HAND), list(L_HAND)
        pts, conf = pts[swap], conf[swap]
    return {"p": pts, "c": conf}


def _seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(P - (a + np.outer(t, ab)), axis=1)


def _skeleton_labels(topo, A, cent, kp, atr_lab, H):
    """Cada cara va al hueso más cercano (distancia menos su grosor); luego los accesorios del análisis
    de ropa (pelo, casco, gafas, mochila, falda) y lo que queda lejos de todo (armas…)."""
    p, c = kp["p"], kp["c"]
    Pc = cent.copy()
    Pc[:, 1] = cent[:, 1] - H / 2  # el esqueleto tiene y desde el centro de la caja
    g = lambda n: p[KP[n]]  # noqa: E731
    ok = lambda *ns: all(c[KP[n]] >= 0.3 for n in ns)  # noqa: E731
    neck = (g("l_sh") + g("r_sh")) / 2
    pelvis = (g("l_hip") + g("r_hip")) / 2
    shw = np.linalg.norm(g("l_sh") - g("r_sh"))
    face_ids = [KP[n] for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear") if c[KP[n]] >= 0.3]
    head = p[face_ids].mean(0) if face_ids else neck + (neck - pelvis) * 0.35
    top = head + (head - neck) * 0.9
    bones = [("torso", pelvis + (neck - pelvis) * 0.12, neck, 0.5 * shw), ("cabeza", neck + (head - neck) * 0.35, top, 0.32 * shw)]
    for s, S in (("l", "_izq"), ("r", "_der")):
        sh, el, wr = g(f"{s}_sh"), g(f"{s}_el"), g(f"{s}_wr")
        hip, kn, an = g(f"{s}_hip"), g(f"{s}_kn"), g(f"{s}_an")
        hand = p[list(L_HAND if s == "l" else R_HAND)]
        hc = c[list(L_HAND if s == "l" else R_HAND)]
        tip = hand[hc >= 0.3].mean(0) if (hc >= 0.3).sum() >= 4 else wr + (wr - el) * 0.45
        tip = wr + (tip - wr) * 1.35  # los dedos llegan más allá del centro de la mano
        if ok(f"{s}_el"):
            bones += [("brazo" + S, sh, el, 0.09 * H), ("brazo" + S, el, wr if ok(f"{s}_wr") else el, 0.075 * H)]
        if ok(f"{s}_wr"):
            bones += [("mano" + S, wr - (wr - el) * 0.04, tip, 0.07 * H)]
        if ok(f"{s}_kn"):
            bones += [("pierna" + S, hip + (hip - kn) * 0.12, kn, 0.11 * H), ("pierna" + S, kn, an if ok(f"{s}_an") else kn, 0.08 * H)]
        if ok(f"{s}_an"):
            toes = [KP[f"{s}_toe"], KP[f"{s}_toe2"], KP[f"{s}_heel"]]
            ft = p[toes][c[toes] >= 0.3]
            toe = ft.mean(0) if len(ft) else an + np.array([0, -0.04 * H, 0])
            bones += [("pie" + S, an + (toe - an) * 0.25, toe, 0.07 * H)]
    keys = [b[0] for b in bones]
    D = np.stack([_seg_dist(Pc, a, b) / r for _, a, b, r in bones], 1)
    names = np.array(keys, dtype=object)[D.argmin(1)]
    dmin = D.min(1)
    # Suavizado: cada cara se queda con lo que dicen sus vecinas (quita picos en los bordes).
    uniq = sorted(set(keys))
    L = np.array([uniq.index(n) for n in names])
    onehot = np.eye(len(uniq))[L]
    deg = np.asarray(A.sum(1)).ravel()[:, None] + 1e-9
    for _ in range(3):
        onehot = 0.5 * onehot + 0.5 * (A @ onehot) / deg
    names = np.array(uniq, dtype=object)[onehot.argmax(1)]
    body = names.copy()
    # Accesorios y pelo según el análisis de ropa.
    above_neck = Pc[:, 1] > neck[1] - 0.03 * H
    for cls, key, where in ((1, "casco", above_neck), (2, "pelo", np.ones(len(L), bool)),
                            (3, "gafas", above_neck), (16, "mochila", Pc[:, 1] > pelvis[1] - 0.1 * H),
                            (5, "falda", Pc[:, 1] < pelvis[1] + 0.05 * H)):
        names[(atr_lab == cls) & where] = key
    # Lejos de todos los huesos y fuera del cuerpo según la ropa: armas, capas, alas…
    names[(dmin > 2.2) & (atr_lab == 0)] = "otros"
    # Un accesorio que casi no ocupa nada suele ser un error del análisis (un brillo en el pelo
    # tomado por gorra): esas caras vuelven a su parte del cuerpo.
    area = topo.area_faces
    for key in ("casco", "gafas", "falda", "mochila", "otros"):
        m = names == key
        if m.any() and area[m].sum() < 0.008 * area.sum():
            names[m] = body[m]
    # Un casco o sombrero de verdad tapa buena parte de la cabeza.
    m = names == "casco"
    head_zone = np.isin(names, ["casco", "pelo", "cabeza"])
    if m.any() and area[m].sum() < 0.3 * area[head_zone].sum():
        names[m] = np.where(atr_lab[m] == 2, "pelo", body[m])
    idx = {k: i for i, k in enumerate(ORDER)}
    lab = np.array([idx[n] for n in names])
    lab = _clean(topo, A, lab, topo.area_faces, min_share=0.002)
    return np.array(ORDER, dtype=object)[lab]


def segment(mesh: trimesh.Trimesh, parser, pose=None, points: int = 900_000, size: int = 512,
            progress=lambda f, m: None):
    """Devuelve (etiquetas por cara como texto, info)."""
    topo = _topology(mesh)
    A = _adjacency(topo)
    lo, hi = mesh.bounds
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2)
    H = float(hi[1] - lo[1])
    progress(0.05, "Muestreando la superficie")
    pts, face, col = _surface_samples(mesh, points)
    nf = len(mesh.faces)
    votes = np.zeros((nf, len(ATR)))
    face_px = {}
    widths = {}
    views0 = {}
    for i, (az, el) in enumerate(VIEWS):
        progress(0.1 + 0.6 * i / len(VIEWS), f"Analizando la vista {i + 1} de {len(VIEWS)} ({parser.device})")
        img, px, py, vis, mask, zbuf = _render(pts, col, center, radius, az, el, size)
        lab, conf = parser(img)
        s = lab.shape[0] / size
        lx = np.clip((px[vis] * s).astype(int), 0, lab.shape[1] - 1)
        ly = np.clip((py[vis] * s).astype(int), 0, lab.shape[0] - 1)
        cls = lab[ly, lx]
        w = conf[ly, lx] * (0.6 if el else 1.0)
        np.add.at(votes, (face[vis], cls), w)
        if el == 0:
            cols = np.nonzero(mask.any(0))[0]
            widths[az] = (cols.max() - cols.min()) if len(cols) else 0
            face_px[az] = int((lab == ATR.index("cara")).sum())
            views0[az] = (img, zbuf, mask)
    progress(0.72, "Repartiendo las etiquetas por la malla")
    P = _fill_and_smooth(A, votes)
    atr_lab = P.argmax(1)
    # Marco del cuerpo: el eje lateral es el de la vista más ancha (brazos abiertos de frente).
    az_w = max(widths, key=widths.get)
    az_front = _front(topo, atr_lab, az_w, face_px, lo, center, H)
    d, r, u = _frame(az_front, 0)
    cent = cent_of(topo, center, lo, d, r)
    kp = None
    if pose is not None:
        progress(0.76, "Buscando el esqueleto (DWPose)")
        kp = keypoints_3d(pose, views0, az_front, center, radius, size)
    if kp is not None:
        names = _skeleton_labels(topo, A, cent_of(topo, center, lo, d, r), kp, atr_lab, H)
        info = {"front_azimuth": az_front, "device": parser.device, "skeleton": True,
                # Para el flujo VTuber: puntos del esqueleto y el marco (mundo = centro + x·r + y·u + z·d).
                "_kp": kp, "_frame": (center, d, r, u), "_H": H, "_lo": lo}
        return names.astype(str), info
    # Sin esqueleto: sólo el análisis de ropa + geometría.
    idx = {p: i for i, p in enumerate(PARTS)}
    g = np.array([idx[GROUP[c]] for c in range(len(ATR))])[atr_lab]
    progress(0.78, "Separando brazos del tronco")
    g = _split_arms(A, cent, g, idx, topo.area_faces, H)
    g = _clean(topo, A, g, topo.area_faces)
    # Izquierda / derecha (del personaje: su izquierda es la derecha de la imagen de frente).
    names = np.array(PARTS, dtype=object)[g]
    side = np.where(cent[:, 0] >= 0, "_izq", "_der")
    sided = np.isin(g, [idx["brazo"], idx["pierna"], idx["pie"]])
    names[sided] = names[sided] + side[sided]
    progress(0.84, "Cortando las manos en la muñeca")
    torso_c = cent[g == idx["torso"]].mean(0) if (g == idx["torso"]).any() else np.array([0, 0.6 * H, 0])
    for s in ("_izq", "_der"):
        arm = np.nonzero(names == "brazo" + s)[0]
        if len(arm):
            hand = _hand_cut(cent, arm, torso_c, H)
            names[arm[hand]] = "mano" + s
    # Pies sin zapato detectado: lo más bajo de cada pierna.
    for s in ("_izq", "_der"):
        if not (names == "pie" + s).any():
            leg = np.nonzero(names == "pierna" + s)[0]
            low = leg[cent[leg, 1] < 0.055 * H]
            names[low] = "pie" + s
    info = {"front_azimuth": az_front, "device": parser.device, "skeleton": False}
    return names.astype(str), info


# ------------------------------------------------------------- huecos
def cap_holes(part: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    """Tapa cada borde abierto con un abanico desde su centro (los cortes entre piezas)."""
    v = np.asarray(part.vertices)
    f = np.asarray(part.faces)
    if not len(f):
        return part, 0
    _, inv = np.unique(np.round(v / max(part.scale, 1e-9), 6), axis=0, return_inverse=True)
    inv = inv.ravel()
    fm = inv[f]
    e = np.c_[fm[:, [0, 1]], fm[:, [1, 2]], fm[:, [2, 0]]].reshape(-1, 2)
    eo = np.c_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]].reshape(-1, 2)
    key = np.sort(e, 1)
    _, first, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    bnd = first[cnt == 1]
    if not len(bnd):
        return part, 0
    nxt = {}
    orig = {}
    for i in bnd:
        a, b = e[i]
        nxt[a] = b
        orig[a] = eo[i][0]
    seen, loops = set(), []
    for start in list(nxt):
        if start in seen:
            continue
        loop, cur = [], start
        while cur in nxt and cur not in seen:
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        if len(loop) >= 3 and cur == start:
            loops.append(loop)
    if not loops:
        return part, 0
    new_v, new_f, uv_new = [], [], []
    uv = part.visual.uv if isinstance(part.visual, trimesh.visual.TextureVisuals) and part.visual.uv is not None else None
    base = len(v)
    for loop in loops:
        ids = [orig[m] for m in loop]
        cidx = base + len(new_v)
        new_v.append(v[ids].mean(0))
        if uv is not None:
            uv_new.append(uv[ids[0]])
        for a, b in zip(ids, ids[1:] + ids[:1]):
            new_f.append([b, a, cidx])  # al revés que el borde: misma orientación que la pieza
    vv = np.vstack([v, new_v])
    ff = np.vstack([f, new_f])
    if uv is not None:
        vis = trimesh.visual.TextureVisuals(uv=np.vstack([uv, uv_new]), material=part.visual.material)
        out = trimesh.Trimesh(vv, ff, visual=vis, process=False)
    else:
        out = trimesh.Trimesh(vv, ff, process=False)
        if isinstance(part.visual, trimesh.visual.ColorVisuals) and part.visual.kind == "vertex":
            vc = part.visual.vertex_colors
            out.visual.vertex_colors = np.vstack([vc, [vc[[orig[m] for m in lp]].mean(0) for lp in loops]]).astype(np.uint8)
    return out, len(loops)


def split(mesh: trimesh.Trimesh, names: np.ndarray, cap: bool = True):
    """[(clave, nombre, malla)] en el orden de ORDER, sólo las que existen."""
    out = []
    for key in ORDER:
        idx = np.nonzero(names == key)[0]
        if not len(idx):
            continue
        p = mesh.submesh([idx], append=True)
        if cap:
            p, _ = cap_holes(p)
        out.append((key, NAMES[key], p))
    return out


def preview(parts) -> trimesh.Scene:
    sc = trimesh.Scene()
    for key, name, p in parts:
        q = trimesh.Trimesh(p.vertices, p.faces, process=False)
        mat = trimesh.visual.material.PBRMaterial(name=key, baseColorFactor=(*COLORS[key], 255),
                                                  metallicFactor=0.0, roughnessFactor=0.7)
        q.visual = trimesh.visual.TextureVisuals(material=mat)
        sc.add_geometry(q, node_name=name, geom_name=key)
    return sc
