"""VTuber 2D: de UNA imagen de frente a un modelo por capas listo para animar (estilo Live2D, propio).

Todo local:
  1. Quitar el fondo (rembg; «isnet-anime» si está descargado, mejor para anime).
  2. MediaPipe Face Landmarker (Apache 2.0) ubica ojos, iris, cejas, boca y el óvalo de la cara.
  3. Por color se separan piel, pelo y rasgos: k-medias en Lab, sembradas con la piel de las
     mejillas y el pelo de encima de la frente.
  4. LaMa (relleno con IA) borra lo que queda tapado: la cara sin ojos/boca/flequillo y el cuerpo sin
     la cabeza, para que al mover la cabeza o parpadear no aparezcan huecos.
  5. Se guardan las capas recortadas (parts/*.png) y rig.json, que lee viewer/vtuber2d.html.

Capas (de atrás hacia delante): cuerpo (con el pelo de atrás), cara, ojos (blanco, iris, pestañas),
cejas, boca y pelo de delante. El visor deforma cada capa con una malla (giro de cabeza con
paralaje, parpadeo, boca, respiración y física del pelo).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config

LANDMARKER_FILE = Path("vtuber") / "face_landmarker.task"
CANVAS_H = 1200

# Índices de MediaPipe Face Mesh (478 puntos). «Pantalla izquierda» = lado derecho de la persona.
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
EYES = {"l": dict(outer=33, inner=133, top=159, bottom=145, iris=468, brow=[70, 63, 105, 66, 107]),
        "r": dict(outer=263, inner=362, top=386, bottom=374, iris=473, brow=[300, 293, 334, 296, 336])}
MOUTH = dict(left=61, right=291, top=13, bottom=14, outer_top=0, outer_bottom=17)
CHEEKS = [205, 425, 50, 280]


def landmarker_path() -> Path:
    return config.MODELS_DIR / LANDMARKER_FILE


def ready() -> bool:
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
    except ImportError:
        return False
    return landmarker_path().exists()


# ------------------------------------------------------------------ utilidades
def _lab(rgb: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32) \
        - np.array([0, 128, 128], np.float32)


def _delta(lab: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return np.linalg.norm(lab - ref[None, None], axis=-1)


def _poly(shape, pts) -> np.ndarray:
    import cv2

    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    import cv2

    if r <= 0:
        return m.astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(m.astype(np.uint8), k).astype(bool)


def _erode(m: np.ndarray, r: int) -> np.ndarray:
    return ~_dilate(~m.astype(bool), r)


def _close(m: np.ndarray, r: int) -> np.ndarray:
    import cv2

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)


def _fill_holes(m: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    return ndimage.binary_fill_holes(m)


def _components_touching(m: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Las manchas de m que tocan la zona seed."""
    from scipy import ndimage

    lab, n = ndimage.label(m)
    keep = np.unique(lab[seed & m])
    keep = keep[keep > 0]
    return np.isin(lab, keep) if len(keep) else np.zeros_like(m)


def _feather(alpha: np.ndarray, r: float = 1.2) -> np.ndarray:
    import cv2

    a = alpha.astype(np.float32)
    return cv2.GaussianBlur(a, (0, 0), r) if r > 0 else a


def _patch_median(rgb, alpha, x, y, r=5):
    h, w = alpha.shape
    x0, x1, y0, y1 = max(0, int(x) - r), min(w, int(x) + r + 1), max(0, int(y) - r), min(h, int(y) + r + 1)
    sel = alpha[y0:y1, x0:x1] > 0.5
    px = rgb[y0:y1, x0:x1][sel]
    return np.median(px, 0) if len(px) else None


# ------------------------------------------------------------------ pasos
def remove_background(img: Image.Image) -> Image.Image:
    """Si la imagen ya trae transparencia se respeta; si no, rembg (isnet-anime si está)."""
    rgba = img.convert("RGBA")
    a = np.asarray(rgba)[..., 3]
    if (a < 250).mean() > 0.02:
        return rgba
    import os

    os.environ.setdefault("U2NET_HOME", str(config.MODELS_DIR / "rembg"))
    from rembg import new_session, remove  # type: ignore

    name = "isnet-anime" if (config.MODELS_DIR / "rembg" / "isnet-anime.onnx").exists() else "u2net"
    return remove(rgba, session=new_session(name)).convert("RGBA")


def fit_canvas(rgba: Image.Image) -> Image.Image:
    """Recorta al personaje (con margen) y lo deja de CANVAS_H de alto."""
    a = np.asarray(rgba)[..., 3]
    ys, xs = np.nonzero(a > 16)
    if not len(xs):
        raise RuntimeError("La imagen quedó vacía al quitar el fondo.")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    m = int(0.06 * max(x1 - x0, y1 - y0))
    box = (max(0, x0 - m), max(0, y0 - m), min(rgba.width, x1 + m), min(rgba.height, y1 + m))
    crop = rgba.crop(box)
    s = CANVAS_H / crop.height
    return crop.resize((max(8, round(crop.width * s)), CANVAS_H), Image.LANCZOS)


def landmarks(rgb: np.ndarray) -> np.ndarray:
    """(478, 2) en píxeles. Prueba también con la imagen ampliada a la cara si falla al principio."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(landmarker_path())),
                                        num_faces=1, min_face_detection_confidence=0.2,
                                        min_face_presence_confidence=0.2)
    det = vision.FaceLandmarker.create_from_options(opts)
    try:
        h, w = rgb.shape[:2]
        for frac in (1.0, 0.6, 0.45):  # la cara suele estar arriba: se prueba también recortando
            ch = int(h * frac)
            crop = np.ascontiguousarray(rgb[:ch])
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
            if r.face_landmarks:
                return np.array([[p.x * w, p.y * ch] for p in r.face_landmarks[0]], np.float32)
    finally:
        det.close()
    raise RuntimeError("No encontré la cara. Usa una imagen de frente, de pecho para arriba, con la cara "
                       "bien visible (sin manos ni objetos delante).")


def _kmeans_labels(lab: np.ndarray, fg: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    px = lab[fg].astype(np.float32)
    sample = px[np.random.default_rng(0).choice(len(px), min(len(px), 60000), replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, _, centers = cv2.kmeans(sample, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    d = np.linalg.norm(lab[..., None, :] - centers[None, None], axis=-1)
    lbl = d.argmin(-1)
    lbl[~fg] = -1
    return lbl, centers


def analyze(rgba: np.ndarray, lm: np.ndarray) -> dict:
    """Máscaras y medidas de la cara a partir de la imagen y los puntos."""
    import cv2

    h, w = rgba.shape[:2]
    rgb = rgba[..., :3]
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    fg = alpha > 0.5
    lab = _lab(rgb)

    oval = lm[FACE_OVAL]
    fc = oval.mean(0)
    face_w = float(oval[:, 0].max() - oval[:, 0].min())
    chin_y = float(lm[152, 1])
    top_y = float(lm[10, 1])
    face_h = chin_y - top_y
    # Las caras anime son más anchas de mejillas que lo que marca MediaPipe: se agranda un poco el óvalo.
    oval_big = fc + (oval - fc) * np.array([1.08, 1.04])
    oval_m = _poly((h, w), oval_big) & fg

    skin = np.median(np.stack([c for c in (_patch_median(rgb, alpha, *lm[i], r=max(3, int(face_w * 0.03)))
                                           for i in CHEEKS) if c is not None]), 0)
    skin_lab = _lab(np.uint8(skin)[None, None])[0, 0]
    d_skin = _delta(lab, skin_lab)
    is_skin = d_skin < 14

    # Pelo: lo que hay sobre la frente (y a los lados de la cara) agrupado por color.
    lbl, centers = _kmeans_labels(lab, fg)
    probe = []
    for dx in (-0.25, 0.0, 0.25):
        x = fc[0] + dx * face_w
        y = top_y - 0.04 * face_h
        c = _patch_median(rgb, alpha, x, y, r=max(3, int(face_w * 0.03)))
        if c is not None:
            probe.append(_lab(np.uint8(c)[None, None])[0, 0])
    hair_lab = np.median(np.stack(probe), 0) if probe else centers[0]
    hair_clusters = [i for i, c in enumerate(centers)
                     if np.linalg.norm(c - hair_lab) < 24 and np.linalg.norm(c - skin_lab) > 10]
    if not hair_clusters:
        hair_clusters = [int(np.linalg.norm(centers - hair_lab, axis=1).argmin())]
    hair = np.isin(lbl, hair_clusters) & ~is_skin
    hair_color_only = hair.copy()
    # El trazo oscuro entre mechones también es pelo.
    dark = (lab[..., 0] < 32) & fg
    hair = _close(hair | (dark & _dilate(hair, 3)), 3) & fg

    # Ojos
    eyes = {}
    for side, ix in EYES.items():
        a, b = lm[ix["outer"]], lm[ix["inner"]]
        c = (a + b) / 2
        ew = float(np.linalg.norm(a - b)) * 1.75
        eh = ew * 0.95
        box = np.zeros((h, w), bool)
        y0, y1 = int(c[1] - eh * 0.55), int(c[1] + eh * 0.45)
        x0, x1 = int(c[0] - ew / 2), int(c[0] + ew / 2)
        box[max(0, y0):y1, max(0, x0):x1] = True
        core = np.zeros((h, w), bool)
        core[int(c[1] - eh * 0.18):int(c[1] + eh * 0.18), int(c[0] - ew * 0.2):int(c[0] + ew * 0.2)] = True
        cand = box & fg & (d_skin > 16) & ~hair_color_only
        m = _components_touching(cand, core)
        m = _fill_holes(_close(m, 2)) & box
        # Las pestañas anime suelen salirse del cuadro: se suma el trazo oscuro pegado al ojo.
        big = np.zeros((h, w), bool)
        big[max(0, int(c[1] - eh * 0.75)):int(c[1] + eh * 0.6), max(0, int(c[0] - ew * 0.7)):int(c[0] + ew * 0.7)] = True
        if m.any():
            dark_px = big & fg & (lab[..., 0] < 42) & ~hair_color_only
            m |= _components_touching(dark_px, _dilate(m, 1))
            m = _fill_holes(_close(m, 2))
        if m.sum() < 20:
            m = box & _poly((h, w), np.array([[x0, c[1]], [c[0], y0], [x1, c[1]], [c[0], y1]], np.float32))
        ys, xs = np.nonzero(m)
        bx = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        # Iris: lo más oscuro/saturado del centro del ojo.
        L = lab[..., 0]
        inner = m & (L < np.percentile(L[m], 55))
        iy, ixs = np.nonzero(inner) if inner.any() else (ys, xs)
        icx, icy = float(np.median(ixs)), float(np.median(iy))
        r_iris = 0.40 * (bx[3] - bx[1])
        iris = m & (((np.arange(w)[None] - icx) ** 2 + (np.arange(h)[:, None] - icy) ** 2) < r_iris ** 2)
        # Pestañas / línea del párpado: trazo oscuro en la parte de arriba del ojo.
        top_band = np.zeros((h, w), bool)
        top_band[bx[1]:int(bx[1] + 0.45 * (bx[3] - bx[1])), :] = True
        lash = _dilate((L < 30) & m & top_band, 1) & m
        eyes[side] = dict(mask=m, iris=iris & ~lash, lash=lash, box=bx, iris_c=(icx, icy), iris_r=r_iris,
                          center=(float(c[0]), float(c[1])))

    # Cejas (si el flequillo no las tapa).
    brows = {}
    for side, ix in EYES.items():
        pts = lm[ix["brow"]]
        bw = float(pts[:, 0].max() - pts[:, 0].min())
        x0, x1 = int(pts[:, 0].min() - bw * 0.15), int(pts[:, 0].max() + bw * 0.15)
        y0, y1 = int(pts[:, 1].min() - bw * 0.25), int(pts[:, 1].max() + bw * 0.12)
        box = np.zeros((h, w), bool)
        box[max(0, y0):y1, max(0, x0):x1] = True
        m = box & fg & (d_skin > 18) & ~hair & ~_dilate(eyes[side]["mask"], 2)
        m = _close(m, 2)
        from scipy import ndimage

        lab_b, nb = ndimage.label(m)
        if nb:
            sizes = ndimage.sum(m, lab_b, range(1, nb + 1))
            m = lab_b == (int(np.argmax(sizes)) + 1)
        ys, xs = np.nonzero(m) if m.any() else (np.array([0]), np.array([0]))
        elongated = (xs.max() - xs.min() + 1) > 2.2 * (ys.max() - ys.min() + 1)
        if m.sum() > 0.0003 * h * w and elongated:
            brows[side] = dict(mask=m, box=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    # Boca
    ml, mr = lm[MOUTH["left"]], lm[MOUTH["right"]]
    mc = (lm[MOUTH["top"]] + lm[MOUTH["bottom"]]) / 2
    mw = float(np.linalg.norm(mr - ml)) * 1.25
    mh = max(mw * 0.55, float(lm[MOUTH["outer_bottom"], 1] - lm[MOUTH["outer_top"], 1]) * 1.3)
    box = np.zeros((h, w), bool)
    box[int(mc[1] - mh / 2):int(mc[1] + mh / 2), int(mc[0] - mw / 2):int(mc[0] + mw / 2)] = True
    core = np.zeros((h, w), bool)
    core[int(mc[1] - mh * 0.2):int(mc[1] + mh * 0.2), int(mc[0] - mw * 0.25):int(mc[0] + mw * 0.25)] = True
    mouth = _components_touching(box & fg & (d_skin > 12), core)
    mouth = _fill_holes(_close(mouth, 2)) & box
    if mouth.sum() < 10:
        mouth = box & _poly((h, w), np.array([[mc[0] - mw / 2, mc[1]], [mc[0], mc[1] - mh / 3],
                                              [mc[0] + mw / 2, mc[1]], [mc[0], mc[1] + mh / 3]], np.float32))
    ys, xs = np.nonzero(mouth)
    mouth_box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    lip = rgb[mouth & (lab[..., 0] < np.percentile(lab[..., 0][mouth], 30))]
    lip_color = np.median(lip, 0) if len(lip) else np.array([120, 50, 60])

    # Pelo de delante: el pelo dentro de una elipse alrededor de la cabeza y por encima de la barbilla.
    yy, xx = np.mgrid[0:h, 0:w]
    hc = np.array([fc[0], top_y + 0.42 * face_h])
    rx, ry = face_w * 0.78, face_h * 0.95
    head_ell = ((xx - hc[0]) / rx) ** 2 + ((yy - hc[1]) / ry) ** 2 < 1.0
    features = np.zeros((h, w), bool)
    for e in eyes.values():
        features |= e["mask"]
    for b in brows.values():
        features |= b["mask"]
    features |= mouth

    hair_front = hair & head_ell & (yy < chin_y + 0.04 * face_h)
    # Dentro de la cara sólo hay pelo arriba (flequillo, hasta los ojos) o en los bordes (mechones);
    # el resto son trazos de la cara (nariz, mejillas) que se parecen de color.
    eye_top = min(e["box"][1] for e in eyes.values())
    edge = oval_m & ~_erode(oval_m, max(2, int(face_w * 0.12)))
    inside_ok = (yy < eye_top + 0.02 * face_h) | edge
    hair_front &= ~oval_m | inside_ok
    hair_front &= ~_dilate(features, max(2, int(face_w * 0.01)))
    hair_front = _components_touching(hair_front, _dilate(oval_m, 4)) | (hair_front & oval_m)
    head = oval_m | hair_front | features

    return dict(alpha=alpha, fg=fg, oval=oval_m, skin=skin, skin_lab=skin_lab, hair=hair, hair_front=hair_front,
                eyes=eyes, brows=brows, mouth=mouth, mouth_box=mouth_box, mouth_c=(float(mc[0]), float(mc[1])),
                mouth_w=mw, lip=lip_color, head=head, features=features, face_c=(float(fc[0]), float(fc[1])),
                face_w=face_w, face_h=face_h, chin_y=chin_y, top_y=top_y, hair_lab=hair_lab)


def _save_part(parts_dir: Path, name: str, rgb: np.ndarray, alpha: np.ndarray, pad: int = 6):
    """Recorta a lo visible (con margen para que el filtro no corte bordes) y guarda PNG RGBA."""
    a = np.clip(alpha, 0, 1)
    ys, xs = np.nonzero(a > 0.01)
    if not len(xs):
        return None
    h, w = a.shape
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(w, xs.max() + 1 + pad), min(h, ys.max() + 1 + pad)
    img = np.dstack([rgb[y0:y1, x0:x1], (a[y0:y1, x0:x1] * 255).astype(np.uint8)])
    Image.fromarray(img, "RGBA").save(parts_dir / f"{name}.png")
    return dict(id=name, file=f"parts/{name}.png", x=int(x0), y=int(y0), w=int(x1 - x0), h=int(y1 - y0))


def build(image_path: Path, out_dir: Path, progress=lambda f, m: None) -> dict:
    """Imagen -> carpeta con parts/*.png, rig.json y preview.png. Devuelve el rig."""
    import cv2

    from . import inpaint as INP

    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(exist_ok=True)
    progress(0.05, "Quitando el fondo")
    rgba_img = fit_canvas(remove_background(Image.open(image_path)))
    rgba = np.asarray(rgba_img).copy()
    h, w = rgba.shape[:2]
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    # Sobre blanco para MediaPipe; el color de fondo no se usa para las capas.
    white = (rgba[..., :3] * alpha[..., None] + 255 * (1 - alpha[..., None])).astype(np.uint8)
    progress(0.2, "Buscando ojos, boca y cejas")
    lm = landmarks(white)
    A = analyze(rgba, lm)
    rgb = rgba[..., :3].copy()
    # Bajo los píxeles transparentes se pone el color vecino: evita bordes oscuros al filtrar texturas.
    bg = alpha < 0.02
    if bg.any():
        _, idx = __import__("scipy.ndimage", fromlist=["x"]).distance_transform_edt(bg, return_indices=True)
        rgb = rgb[idx[0], idx[1]]

    progress(0.35, "Cuerpo sin la cabeza (relleno con IA)")
    # Debajo de la cabeza el cuerpo queda liso, del color del pelo: el relleno con IA sólo funde el borde.
    # Si la IA rellenara todo el hueco inventaría ojos y otra cara («cabeza fantasma» al girar).
    body_hole = _dilate(A["oval"] | A["hair_front"] | A["features"], max(3, int(A["face_w"] * 0.025)))
    hair_rgb = cv2.cvtColor(np.uint8([[[(A["hair_lab"][0] * 255 / 100), A["hair_lab"][1] + 128,
                                       A["hair_lab"][2] + 128]]]), cv2.COLOR_LAB2RGB)[0, 0]
    src = rgb.copy()
    src[bg] = hair_rgb
    src[body_hole] = hair_rgb
    ring = body_hole & ~_erode(body_hole, max(4, int(A["face_w"] * 0.06)))
    body_rgb = INP.inpaint(src, ring & (alpha > 0.02), margin=0.5)
    body_rgb[body_hole & ~ring] = hair_rgb
    body_rgb = np.where(_dilate(body_hole, 2)[..., None],
                        cv2.GaussianBlur(body_rgb, (0, 0), 2.0), body_rgb).astype(np.uint8)
    body_alpha = alpha.copy()

    # Mechones laterales (los que caen junto a la cara y sobre los hombros): capa propia con física. Se
    # quitan del cuerpo: donde tapaban ropa o cuello se rellena con IA; donde había fondo queda transparente.
    progress(0.45, "Separando los mechones laterales")
    yy0, _ = np.mgrid[0:h, 0:w]
    eyes_top0 = min((e["box"][1] for e in A["eyes"].values()), default=A["face_c"][1])
    side = A["hair"] & A["fg"] & ~_dilate(A["head"], max(3, int(A["face_w"] * 0.02))) & (yy0 > eyes_top0)
    n_lbl, lbl = cv2.connectedComponents(side.astype(np.uint8))
    if n_lbl > 1:
        areas = np.bincount(lbl.ravel())
        keep = np.zeros(n_lbl, bool)
        keep[1:] = areas[1:] > 0.0015 * h * w
        side = keep[lbl]
    side_hair = None
    if side.sum() > 0.004 * h * w:
        torso = _fill_holes(_close(A["fg"] & ~side, max(5, int(0.03 * w)))) & A["fg"]
        under = _dilate(side, 2) & torso & ~body_hole
        if under.any():
            body_rgb = INP.inpaint(body_rgb, under, margin=0.15)
        gone = side & ~torso
        body_alpha = body_alpha * (1 - _feather(gone, 1.0))
        side_hair = side

    progress(0.55, "Cara limpia (sin ojos, boca ni flequillo)")
    # Se borran ojos, cejas y boca, pero no los mechones que cruzan cerca de los ojos: esos no tienen capa
    # propia y, si se borraran, quedaría una mancha de piel junto al ojo.
    feat_d = _dilate(A["features"], max(3, int(A["face_w"] * 0.03)))
    near_hair = A["hair"] & ~_dilate(A["features"], max(3, int(A["face_w"] * 0.02))) & ~A["hair_front"]
    face_hole = (feat_d & ~near_hair) | (A["hair_front"] & _dilate(A["oval"], 6))
    face_src = rgb.copy()
    face_src[~A["fg"]] = np.uint8(A["skin"])
    face_rgb = INP.inpaint(face_src, face_hole & _dilate(A["oval"], 6), margin=0.3)
    face_alpha = _feather(_dilate(A["oval"], 2), 1.5) * alpha

    progress(0.75, "Separando ojos, iris, pestañas, cejas y boca")
    parts = []

    def add(name, rgb_, a_, group, depth, z, mat=None, **extra):
        p = _save_part(parts_dir, name, rgb_, a_)
        if p:
            p.update(group=group, depth=depth, z=z, **extra)
            if mat is not None:  # mapa de zonas para cambiar colores: R piel, G pelo, B ropa
                x, y = p["x"], p["y"]
                crop = (np.clip(mat[y:y + p["h"], x:x + p["w"]], 0, 1) * 255).astype(np.uint8)
                Image.fromarray(crop, "RGB").save(parts_dir / f"{name}_zonas.png")
                p["mat"] = f"parts/{name}_zonas.png"
            parts.append(p)
        return p

    # Zonas para la paleta (piel, pelo, ropa). Se calculan sobre la imagen original y se ajustan por capa:
    # bajo la cabeza el cuerpo se rellenó con pelo; la cara limpia es toda piel.
    # Piel = color de piel unido a la cara (cuello, escote); el mismo color suelto (pelo claro) es pelo.
    lab_img = _lab(rgb)
    d_skin = _delta(lab_img, A["skin_lab"])
    sk = (d_skin < 22) & A["fg"]
    yy, xx = np.mgrid[0:h, 0:w]
    fcx, fw_, chin = A["face_c"][0], A["face_w"], A["chin_y"]
    # Bajo la barbilla, en el centro, hay cuello, escote o ropa, no pelo; arriba de la barbilla la
    # capa del cuerpo queda tapada por la cara, así que allí la piel no hace falta.
    chest = (yy > chin - 0.05 * A["face_h"]) & (np.abs(xx - fcx) < 0.5 * fw_)
    core = _components_touching(_erode(sk & chest, 1), _dilate(A["oval"], 3) | (chest & (yy < chin + 0.3 * A["face_h"])))
    core = _dilate(core, 1) & sk & (yy > chin - 0.05 * A["face_h"])
    hair_like = (A["hair"] | sk | (_delta(lab_img, np.asarray(A["hair_lab"])) < 22)) & A["fg"] & ~core & ~chest
    hair_w = _feather(hair_like, 1.0)
    skin_w = _feather(core, 1.0) * (1 - hair_w)
    cloth_w = np.clip(1 - skin_w - hair_w, 0, 1) * A["fg"] * ~_dilate(A["head"], 2)
    body_mat = np.dstack([skin_w, hair_w, cloth_w])
    body_mat[body_hole] = (0, 1, 0)
    # Cara limpia: piel, salvo los mechones que quedaron dentro del óvalo (los huecos de ojos y boca se
    # rellenaron con piel).
    eyes_top = min((e["box"][1] for e in A["eyes"].values()), default=A["face_c"][1])
    d_hair = _delta(lab_img, np.asarray(A["hair_lab"]))
    forehead = (yy < eyes_top - 0.02 * A["face_h"]) & (d_hair < d_skin)  # flequillo claro (rubio, blanco)
    face_hair = _feather((A["hair"] | forehead) & A["oval"] & ~face_hole, 1.0)
    face_mat = np.dstack([1 - face_hair, face_hair, np.zeros_like(face_hair)]).astype(np.float32)
    hair_mat = np.zeros((h, w, 3), np.float32)
    hair_mat[..., 1] = 1

    def ref(mask, fallback):
        px = rgb[mask & A["fg"]]
        return (np.median(px, 0) if len(px) > 30 else np.asarray(fallback)).tolist()

    add("cuerpo", body_rgb, body_alpha, "body", 0.0, 0, mat=body_mat)
    if side_hair is not None:
        add("pelo_lados", rgb, _feather(side_hair, 0.8) * alpha, "hair_side", 0.6, 5, mat=hair_mat)
    add("cara", face_rgb, face_alpha, "head", 1.0, 10, mat=face_mat)
    eye_meta = {}
    for side, e in A["eyes"].items():
        m = e["mask"]
        # Blanco del ojo: el iris se rellena con el color del blanco para poder mover la mirada.
        white_rgb = rgb.copy()
        L = _lab(rgb)[..., 0]
        sclera_px = rgb[m & ~e["iris"] & ~e["lash"] & (L > np.percentile(L[m], 70))]
        sclera = np.median(sclera_px, 0) if len(sclera_px) else np.array([245, 245, 250])
        white_rgb[e["iris"]] = np.uint8(sclera)
        white_rgb = cv2.inpaint(np.ascontiguousarray(white_rgb), (e["iris"] & ~_dilate(~m, 1)).astype(np.uint8),
                                3, cv2.INPAINT_TELEA)
        white_rgb[e["iris"]] = (0.75 * white_rgb[e["iris"]] + 0.25 * sclera).astype(np.uint8)
        x0, y0, x1, y1 = e["box"]
        common = dict(eye=side)
        add(f"ojo_{side}", white_rgb, _feather(m, 0.8) * alpha, "eye", 1.25, 20, part="blanco", **common)
        add(f"iris_{side}", rgb, _feather(e["iris"], 0.8) * alpha, "eye", 1.3, 21, part="iris", **common)
        add(f"pestanas_{side}", rgb, _feather(e["lash"], 0.6) * alpha, "eye", 1.3, 22, part="pestanas", **common)
        lash_px = rgb[e["lash"]]
        eye_meta[side] = dict(box=[x0, y0, x1, y1], center=[(x0 + x1) / 2, (y0 + y1) / 2],
                              lower=float(y1 - 0.12 * (y1 - y0)), upper=float(y0 + 0.08 * (y1 - y0)),
                              iris=[e["iris_c"][0], e["iris_c"][1], e["iris_r"]],
                              lash_color=(np.median(lash_px, 0) if len(lash_px) else np.array([40, 30, 40])).tolist())
    brow_meta = {}
    for side, b in A["brows"].items():
        add(f"ceja_{side}", rgb, _feather(b["mask"], 0.7) * alpha, "brow", 1.25, 23, brow=side)
        brow_meta[side] = dict(box=list(b["box"]))
    # Boca en dos labios: al hablar el de abajo baja con la mandíbula y se ve el interior entre los dos.
    my = int(round(A["mouth_c"][1]))
    yy_m = np.arange(h)[:, None]
    up_m, lo_m = A["mouth"] & (yy_m <= my), A["mouth"] & (yy_m > my)
    if up_m.sum() > 20 and lo_m.sum() > 20:
        add("labio_sup", rgb, _feather(up_m, 0.8) * alpha, "mouth", 1.25, 24, part="sup")
        add("labio_inf", rgb, _feather(lo_m, 0.8) * alpha, "mouth", 1.25, 25, part="inf")
    else:
        add("boca", rgb, _feather(A["mouth"], 0.8) * alpha, "mouth", 1.25, 24)
    add("pelo_delante", rgb, _feather(A["hair_front"], 0.8) * alpha, "hair", 1.45, 30, mat=hair_mat)
    iris_any = np.zeros((h, w), bool)
    for e in A["eyes"].values():
        iris_any |= e["iris"]
    brow_any = np.zeros((h, w), bool)
    for b in A["brows"].values():
        brow_any |= b["mask"]

    progress(0.9, "Guardando el modelo")
    fc, fw, fh = A["face_c"], A["face_w"], A["face_h"]
    rig = dict(
        version=1, width=w, height=h,
        parts=sorted(parts, key=lambda p: p["z"]),
        face=dict(center=list(fc), width=fw, height=fh, chin=A["chin_y"], top=A["top_y"],
                  neck=[fc[0], A["chin_y"] + 0.12 * fh]),
        eyes=eye_meta, brows=brow_meta,
        mouth=dict(center=list(A["mouth_c"]), width=A["mouth_w"], box=list(A["mouth_box"]),
                   lip=np.asarray(A["lip"]).tolist()),
        colors=dict(skin=np.asarray(A["skin"]).tolist(), hair=ref(hair_like, hair_rgb),
                    cloth=ref(cloth_w > 0.6, [128, 128, 128]), eyes=ref(iris_any, [90, 60, 40]),
                    brows=ref(brow_any, hair_rgb)),
        landmarks=lm[:468].round(1).tolist(),
    )
    (out_dir / "rig.json").write_text(json.dumps(rig, ensure_ascii=False), encoding="utf-8")
    rgba_img.save(out_dir / "original.png")
    _preview(out_dir, rig)
    progress(1.0, "Listo")
    return rig


def _preview(out_dir: Path, rig: dict) -> None:
    """Las capas apiladas (para comprobar) y una hoja con cada capa por separado."""
    W, H = rig["width"], rig["height"]
    comp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for p in rig["parts"]:
        comp.alpha_composite(Image.open(out_dir / p["file"]), (p["x"], p["y"]))
    comp.save(out_dir / "preview.png")
