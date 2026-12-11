"""Exporta un VTuber 2D (rig.json + parts/*.png) a un PSD por capas con nombres estándar.

Los nombres siguen la convención que reconocen los generadores de rig (PSD2Live) y que usan los riggers de
Live2D: face, eyewhite-l, irides-l, eyelash-l, eyebrow-l, mouth, front hair… Así el PSD se puede abrir en
Cubism Editor para riggear a mano o convertir a .moc3 automáticamente.
«-l» es el lado izquierdo de la imagen.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

# id de la capa -> nombre en el PSD
NAMES = {
    "cuerpo": "body",
    "cara": "face",
    "ojo_l": "eyewhite-l", "ojo_r": "eyewhite-r",
    "iris_l": "irides-l", "iris_r": "irides-r",
    "pestanas_l": "eyelash-l", "pestanas_r": "eyelash-r",
    "ceja_l": "eyebrow-l", "ceja_r": "eyebrow-r",
    "boca": "mouth",
    "labio_sup": "upper lip", "labio_inf": "lower lip",
    "pelo_delante": "front hair",
    "pelo_lados": "side hair",
}


def export_psd(rig_path: Path, out_path: Path) -> Path:
    """rig.json -> PSD del tamaño del lienzo, con una capa por pieza en su sitio y en orden (z)."""
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer

    rig_path = Path(rig_path)
    rig = json.loads(rig_path.read_text(encoding="utf-8"))
    base = rig_path.parent
    w, h = int(rig["width"]), int(rig["height"])
    psd = PSDImage.new("RGBA", (w, h))
    for p in sorted(rig["parts"], key=lambda p: p["z"]):
        img = Image.open(base / p["file"]).convert("RGBA")
        name = NAMES.get(p["id"], p["id"])
        layer = PixelLayer.frompil(img, psd, name, int(p["y"]), int(p["x"]))
        psd.append(layer)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    psd.save(str(out_path))
    return out_path
