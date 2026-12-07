"""Utilidades de malla compartidas (CPU, sin GPU)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def load_mesh(path: Path) -> trimesh.Trimesh:
    """Carga cualquier GLB/OBJ/PLY y lo aplana a un único Trimesh."""
    loaded = trimesh.load(str(path), force=None)
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.dump()) if hasattr(loaded, "dump") else list(loaded.geometry.values())
        if not geoms:
            raise ValueError(f"La escena {path.name} no tiene geometría")
        if len(geoms) == 1:
            return geoms[0]
        return trimesh.util.concatenate(geoms)
    return loaded


def normalize(mesh: trimesh.Trimesh, height: float = 1.0) -> trimesh.Trimesh:
    """Centra en X/Z, apoya en Y=0 y escala a la altura pedida (Y-up, como glTF)."""
    mesh = mesh.copy()
    bmin, bmax = mesh.bounds
    size = bmax - bmin
    scale = height / max(size[1], 1e-6)
    center = (bmin + bmax) / 2
    mesh.apply_translation([-center[0], -bmin[1], -center[2]])
    mesh.apply_scale(scale)
    return mesh


def stats(mesh: trimesh.Trimesh) -> dict:
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "bounds": np.round(mesh.bounds, 4).tolist(),
    }


def save_glb(mesh: trimesh.Trimesh, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(path), file_type="glb")
    return path
