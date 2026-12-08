"""Perfiles de VRAM: cómo usar la tarjeta según cuánta memoria tiene.

"auto" mira la VRAM de la GPU (12 GB → perfil "12", 24 GB → perfil "24"…). Se puede
forzar con CRONO3D_VRAM_PROFILE o desde Requisitos → «Perfil de GPU» (data/settings.json).
Si mañana se cambia la RTX 3060 por una de 24 GB, no hay que tocar nada: el perfil
se elige solo al arrancar y la app ofrece las opciones más pesadas.

Sin NVIDIA el perfil es "cpu": los pasos de IA usan los modelos de CPU (TripoSR, SD-Turbo).
"""
from __future__ import annotations

import os
from functools import lru_cache

from . import config

# Campos:
#  low_vram       descarga a RAM partes del modelo de textura (más lento, cabe en menos VRAM)
#  keep_models    deja cargados en VRAM los modelos entre pasos si hay sitio (menos espera)
#  octree_default resolución de la forma por defecto; octree_max la mayor que se ofrece
#  num_chunks     puntos por tanda al extraer la malla (más = más rápido y más VRAM)
#  bake_max       tamaño máximo de textura horneada
#  esrgan_tile    tamaño de bloque del escalado de texturas con IA
PROFILES: dict[str, dict] = {
    "cpu": dict(label="Sin GPU (CPU)", vram=0, low_vram=True, keep_models=False, octree_default=256,
                octree_max=256, num_chunks=8000, bake_max=4096, esrgan_tile=256),
    "8": dict(label="8 GB", vram=8, low_vram=True, keep_models=False, octree_default=256,
              octree_max=256, num_chunks=8000, bake_max=4096, esrgan_tile=256),
    "12": dict(label="12 GB (RTX 3060)", vram=12, low_vram=True, keep_models=False, octree_default=256,
               octree_max=384, num_chunks=20000, bake_max=4096, esrgan_tile=512),
    "16": dict(label="16 GB", vram=16, low_vram=False, keep_models=False, octree_default=384,
               octree_max=384, num_chunks=50000, bake_max=8192, esrgan_tile=768),
    "24": dict(label="24 GB o más (RTX 3090/4090/5090)", vram=24, low_vram=False, keep_models=True,
               octree_default=384, octree_max=512, num_chunks=100000, bake_max=8192, esrgan_tile=1024),
}
# Lo que ocupa cada modelo en VRAM (GB, aprox.) para decidir si cabe junto a los ya cargados.
MODEL_GB = {"hy21_shape": 10, "hy2mini_shape": 6, "hy2mv_shape": 7, "hy2_paint": 12, "sf3d": 6, "sdxl_turbo": 7}


def tier_for(vram_gb: float) -> str:
    if vram_gb >= 20:
        return "24"
    if vram_gb >= 14:
        return "16"
    if vram_gb >= 10:
        return "12"
    return "8"


def requested() -> str:
    return (os.environ.get("CRONO3D_VRAM_PROFILE") or config.SETTINGS.get("vram_profile") or "auto").lower()


@lru_cache(maxsize=1)
def active() -> dict:
    """El perfil en uso, con "id", "auto" (si se detectó solo) y la VRAM real."""
    from .gpu import gpu_info

    info = gpu_info()
    want = requested()
    vram = float(info.get("vram_gb") or 0) if info.get("cuda") else 0.0
    if want in PROFILES:
        pid = want
    else:
        pid = tier_for(vram) if info.get("cuda") else "cpu"
    p = dict(PROFILES[pid], id=pid, auto=want not in PROFILES, detected_vram_gb=vram)
    if config.LOW_VRAM_ENV is not None:  # CRONO3D_LOW_VRAM manda sobre el perfil
        p["low_vram"] = config.LOW_VRAM_ENV
    return p


def get(key: str):
    return active()[key]
