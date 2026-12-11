"""Rellenar zonas de una imagen (borrar ojos, boca, pelo…) con LaMa en ONNX (Apache 2.0).

Sin el modelo (Requisitos → «Relleno con IA (LaMa)») se usa el relleno de OpenCV (Telea), más pobre
pero instantáneo. LaMa trabaja a 512×512: se recorta un cuadro alrededor de la zona, se rellena y
sólo se copian de vuelta los píxeles de la máscara.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import config

MODEL_FILE = Path("inpaint") / "lama_fp32.onnx"
_SESSION = {}


def model_path() -> Path:
    return config.MODELS_DIR / MODEL_FILE


def ready() -> bool:
    return model_path().exists()


def _session():
    if "lama" not in _SESSION:
        import onnxruntime as ort  # type: ignore

        provs = [p for p in ("CUDAExecutionProvider",) if p in ort.get_available_providers()]
        _SESSION["lama"] = ort.InferenceSession(str(model_path()), providers=provs + ["CPUExecutionProvider"])
    return _SESSION["lama"]


def _box(mask: np.ndarray, margin: float = 0.6) -> tuple[int, int, int, int]:
    """Cuadro (x0, y0, x1, y1) que contiene la máscara con margen de contexto alrededor."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(max(x1 - x0, y1 - y0) * (1 + margin)) + 16
    side = min(max(side, 64), max(h, w))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    bx0 = int(np.clip(cx - side // 2, 0, max(0, w - side)))
    by0 = int(np.clip(cy - side // 2, 0, max(0, h - side)))
    return bx0, by0, min(w, bx0 + side), min(h, by0 + side)


def inpaint(rgb: np.ndarray, mask: np.ndarray, margin: float = 0.6) -> np.ndarray:
    """rgb (H,W,3) uint8 y mask (H,W) bool -> rgb con la máscara rellenada."""
    import cv2

    mask = mask.astype(bool)
    if not mask.any():
        return rgb.copy()
    out = rgb.copy()
    x0, y0, x1, y1 = _box(mask, margin)
    crop, m = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    if not ready():
        filled = cv2.inpaint(np.ascontiguousarray(crop), m.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
        out[y0:y1, x0:x1][m] = filled[m]
        return out
    h, w = crop.shape[:2]
    img = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mk = cv2.resize(m.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST)
    mk = cv2.dilate(mk, np.ones((3, 3), np.uint8)).astype(np.float32)
    res = _session().run(None, {"image": img.transpose(2, 0, 1)[None], "mask": mk[None, None]})[0][0]
    res = np.clip(res.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    res = cv2.resize(res, (w, h), interpolation=cv2.INTER_CUBIC)
    # Fundido suave en el borde de la máscara: sin costuras ni escalones al pegar el relleno.
    wgt = cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)
    wgt = np.maximum(wgt, m.astype(np.float32))[..., None]
    out[y0:y1, x0:x1] = (res * wgt + crop * (1 - wgt)).round().astype(np.uint8)
    return out
