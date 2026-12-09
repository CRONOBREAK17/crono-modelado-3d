"""Impresión 3D: revisa si el modelo se puede imprimir y lo exporta a STL / 3MF en milímetros.

Revisa: malla cerrada (huecos), aristas no-manifold, piezas sueltas, caras invertidas, paredes
más delgadas que la boquilla y voladizos que necesitan soportes. Todo con numpy/scipy (CPU).
Los modelos de la app están en metros con Y hacia arriba; las impresoras usan milímetros con Z
hacia arriba, así que se escala al alto pedido y se gira.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import trimesh


def to_print_space(mesh: trimesh.Trimesh, height_mm: float) -> trimesh.Trimesh:
    """Escala al alto pedido (mm), pasa de Y-arriba a Z-arriba y lo apoya centrado en la cama."""
    m = mesh.copy()
    h = float(m.extents[1]) or 1.0
    s = float(height_mm) / h if height_mm and height_mm > 0 else 1000.0  # sin alto: metros -> mm
    v = np.asarray(m.vertices, float) * s
    v = np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])  # (x, y, z) Y-arriba -> Z-arriba
    v[:, 0] -= (v[:, 0].min() + v[:, 0].max()) / 2
    v[:, 1] -= (v[:, 1].min() + v[:, 1].max()) / 2
    v[:, 2] -= v[:, 2].min()
    return trimesh.Trimesh(v, np.asarray(m.faces), process=False)


def repair(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """Arreglos seguros: une vértices, quita caras repetidas o degeneradas, orienta y tapa huecos chicos."""
    m = trimesh.Trimesh(m.vertices, m.faces, process=True)
    m.update_faces(m.unique_faces())
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(m)
    trimesh.repair.fill_holes(m)
    return m


def _edge_counts(m: trimesh.Trimesh) -> tuple[int, int]:
    """(aristas de borde = huecos, aristas no-manifold)."""
    e = np.sort(m.edges, axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum()), int((counts > 2).sum())


def _thin_fraction(m: trimesh.Trimesh, min_wall: float, n: int = 20000) -> tuple[float, np.ndarray]:
    """Fracción de la superficie con pared más delgada que min_wall (mm), con su ubicación.

    Desde cada punto de muestra lanza un rayo hacia dentro (contra la normal) y mira si choca con
    otra cara antes de min_wall. Sólo prueba las caras cercanas (árbol KD de centros), sin rtree."""
    from scipy.spatial import cKDTree

    if len(m.faces) == 0 or min_wall <= 0:
        return 0.0, np.zeros((0, 3))
    pts, fi = trimesh.sample.sample_surface(m, n, seed=1)
    if len(pts) == 0:
        return 0.0, np.zeros((0, 3))
    nor = m.face_normals[fi]
    tri = m.triangles
    tree = cKDTree(m.triangles_center)
    edge = float(np.percentile(m.edges_unique_length, 99)) if len(m.edges_unique_length) else 0.0
    radius = min_wall + edge
    thin = np.zeros(len(pts), bool)
    for i, cand in enumerate(tree.query_ball_point(pts, r=radius)):
        cand = [c for c in cand if c != fi[i]]
        if not cand:
            continue
        T = tri[cand]
        d = -nor[i]
        o = pts[i] + d * 1e-5
        e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        h = np.cross(d, e2)
        a = (e1 * h).sum(1)
        ok = np.abs(a) > 1e-12
        f = 1.0 / np.where(ok, a, 1.0)
        sv = o - T[:, 0]
        u = f * (sv * h).sum(1)
        q = np.cross(sv, e1)
        v = f * (q @ d)
        t = f * (e2 * q).sum(1)
        thin[i] = bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < min_wall)).any())
    return float(thin.mean()), pts[thin]


def analyze(m: trimesh.Trimesh, min_wall_mm: float = 1.0, max_faces: int = 400_000) -> dict:
    """Informe de imprimibilidad de una malla ya en mm y Z-arriba."""
    work = m
    if len(m.faces) > max_faces:
        try:  # la revisión de paredes no necesita millones de caras
            import fast_simplification

            v, f = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces),
                                                target_reduction=1 - max_faces / len(m.faces))
            work = trimesh.Trimesh(v, f, process=False)
        except ImportError:
            pass
    holes, nonmanifold = _edge_counts(m)
    labels = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
    bodies = int(labels.max() + 1) if len(labels) else 0
    watertight = holes == 0 and nonmanifold == 0
    size = m.extents
    area = m.area_faces
    z0 = m.bounds[0][2]
    centers_z = m.triangles_center[:, 2]
    # Voladizo: cara que mira hacia abajo más de 45° y no está apoyada en la cama.
    over = (m.face_normals[:, 2] < -0.7071) & (centers_z > z0 + 0.5)
    overhang = float(area[over].sum() / max(area.sum(), 1e-9))
    thin, _ = _thin_fraction(work, min_wall_mm)
    vol = float(abs(m.volume)) / 1000.0 if watertight else None  # cm³
    issues, tips = [], []
    if holes:
        issues.append(f"Tiene huecos ({holes:,} aristas abiertas): el laminador puede fallar.")
        tips.append("Marca «Reparar» para tapar los huecos chicos.")
    if nonmanifold:
        issues.append(f"{nonmanifold:,} aristas no-manifold (más de dos caras en una arista).")
    if not m.is_winding_consistent:
        issues.append("Hay caras invertidas.")
        tips.append("«Reparar» las orienta hacia afuera.")
    if bodies > 1:
        issues.append(f"Son {bodies} piezas sueltas: revisa que no queden flotando.")
    if thin > 0.02:
        issues.append(f"{thin * 100:.0f} % de la superficie tiene paredes de menos de {min_wall_mm:g} mm.")
        tips.append("Súbele el alto, o engrosa esas zonas: con paredes tan finas no imprime bien.")
    if overhang > 0.05:
        tips.append(f"{overhang * 100:.0f} % de la superficie son voladizos de más de 45°: activa soportes.")
    return {
        "printable": watertight and thin <= 0.02 and bodies >= 1,
        "watertight": watertight, "holes": holes, "non_manifold": nonmanifold, "bodies": bodies,
        "inverted": not bool(m.is_winding_consistent),
        "size_mm": [round(float(x), 1) for x in size],
        "volume_cm3": round(vol, 2) if vol is not None else None,
        "pla_grams": round(vol * 1.24, 1) if vol is not None else None,
        "thin_fraction": round(thin, 4), "min_wall_mm": min_wall_mm,
        "overhang_fraction": round(overhang, 4),
        "faces": int(len(m.faces)), "issues": issues, "tips": tips,
    }


def export_3mf(m: trimesh.Trimesh, path: Path, name: str = "modelo") -> Path:
    """3MF mínimo (sin lxml): una malla en milímetros."""
    v = np.asarray(m.vertices, float)
    f = np.asarray(m.faces, int)
    verts = "".join(f'<vertex x="{a:.4f}" y="{b:.4f}" z="{c:.4f}"/>' for a, b, c in v)
    tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
    safe = "".join(ch for ch in name if ch.isalnum() or ch in " -_") or "modelo"
    model = ('<?xml version="1.0" encoding="UTF-8"?>'
             '<model unit="millimeter" xml:lang="es" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<metadata name="Title">{safe}</metadata><metadata name="Application">CRONO MODELADO 3D</metadata>'
             f'<resources><object id="1" type="model" name="{safe}"><mesh><vertices>{verts}</vertices>'
             f'<triangles>{tris}</triangles></mesh></object></resources>'
             '<build><item objectid="1"/></build></model>')
    types = ('<?xml version="1.0" encoding="UTF-8"?>'
             '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
             '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", types)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)
    return path


def summary(r: dict) -> str:
    sx, sy, sz = r["size_mm"]
    head = "Listo para imprimir" if r["printable"] else "Necesita arreglos para imprimir"
    vol = f" · {r['volume_cm3']:g} cm³ (~{r['pla_grams']:g} g de PLA macizo)" if r["volume_cm3"] else ""
    return f"{head}: {sx:g} × {sy:g} × {sz:g} mm{vol}"
