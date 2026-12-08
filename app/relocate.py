"""Mueve la carpeta de modelos de IA a otro sitio, archivo por archivo.

En el mismo disco cada archivo sólo se renombra (instantáneo); en otro disco se
copia y se borra el original. Si en el destino ya existe un archivo igual, se
conserva el del destino y el original se deja donde estaba.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path


def plan(src: Path) -> list[tuple[Path, int]]:
    files = []
    for root, _dirs, names in os.walk(src):
        for n in names:
            f = Path(root) / n
            try:
                files.append((f, 0 if f.is_symlink() else f.stat().st_size))
            except OSError:
                pass
    return files


def move_tree(src: Path, dest: Path, progress=lambda done, total, name: None) -> dict:
    """Mueve el contenido de src dentro de dest. Devuelve {"moved", "skipped", "errors"}."""
    src, dest = Path(src), Path(dest)
    files = plan(src)
    total = sum(s for _, s in files) or 1
    done = 0
    out = {"moved": 0, "skipped": 0, "errors": []}
    for f, size in files:
        target = dest / f.relative_to(src)
        progress(done, total, str(f.relative_to(src)))
        try:
            if target.exists():
                out["skipped"] += 1
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), str(target))
                out["moved"] += 1
        except OSError as exc:
            out["errors"].append(f"{f}: {exc}")
        done += size
    progress(total, total, "")
    # Quita las carpetas que quedaron vacías (nunca la carpeta raíz: puede ser un enlace).
    for root, _dirs, _names in sorted(os.walk(src), key=lambda x: -len(x[0])):
        if Path(root) != src:
            try:
                os.rmdir(root)
            except OSError:
                pass
    return out
