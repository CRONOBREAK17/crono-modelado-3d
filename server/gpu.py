"""Detección de GPU sin exigir torch instalado."""
from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def gpu_info() -> dict:
    try:
        import torch  # type: ignore
    except Exception:
        return {"cuda": False, "reason": "torch no instalado"}
    if not torch.cuda.is_available():
        return {"cuda": False, "reason": "CUDA no disponible"}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda": True,
        "name": props.name,
        "vram_gb": round(props.total_memory / 1024**3, 1),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def free_vram() -> None:
    """Libera la caché de CUDA entre modelos (clave con 12 GB)."""
    try:
        import gc

        import torch  # type: ignore

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
