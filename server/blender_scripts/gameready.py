"""Deja un modelo listo para el juego, en un paso y conservando UV y textura.

Pasos (cada uno opcional, en este orden):
  limpiar      une vértices repetidos, quita sueltos y rellena huecos
  simetría     copia una mitad sobre la otra (eje X)
  abrir/vaciar corta por arriba a cierta altura y da grosor a la pared (botes, macetas, tazas…)
  pivote       origen en la base, centrado; opcionalmente escala a una altura real en metros (la final)
  LODs         copias con menos triángulos: _LOD1, _LOD2, _LOD3
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import bmesh  # type: ignore  # noqa: E402
import bpy  # type: ignore  # noqa: E402
from mathutils import Vector  # type: ignore  # noqa: E402

import _common as c  # noqa: E402

LOD_RATIOS = (0.5, 0.25, 0.12)


def bounds(obj):
    vs = [v.co for v in obj.data.vertices]
    lo = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    hi = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    return lo, hi


def shift(obj, offset: Vector) -> None:
    for v in obj.data.vertices:
        v.co += offset
    obj.data.update()


def export_selected_glb(objs, path):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_yup=True, use_selection=True)


try:
    a = c.args()
    c.clean_scene()
    obj = c.join_meshes(c.import_any(a["input"]))
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.name = a.get("name") or "Modelo"
    obj.data.name = obj.name
    done = []
    lo, hi = bounds(obj)
    size = max(hi - lo)
    # Centrar en X/Y: la simetría y el pivote trabajan alrededor del centro.
    shift(obj, Vector((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, 0)))

    if a.get("clean", True):
        me = obj.data
        bm = bmesh.new()
        bm.from_mesh(me)
        before = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=size * 1e-4)
        loose = [v for v in bm.verts if not v.link_faces]
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
        filled = 0
        if a.get("fill_holes", True):
            edges = [e for e in bm.edges if e.is_boundary]
            if edges:
                res = bmesh.ops.holes_fill(bm, edges=edges, sides=0)
                filled = len(res.get("faces", []))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        me.update()
        done.append(f"limpieza ({before - len(me.vertices)} vértices unidos, {filled} huecos)")

    sym = a.get("symmetry") or ""
    if sym in ("+x", "-x"):
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        # "+x": conserva la mitad +X y la copia sobre la -X.
        bpy.ops.mesh.symmetrize(direction="POSITIVE_X" if sym == "+x" else "NEGATIVE_X",
                                threshold=size * 1e-3)
        bpy.ops.object.mode_set(mode="OBJECT")
        done.append("simetría " + sym.upper())

    opened = None
    open_h = float(a.get("open_height") or 0)
    open_auto = bool(a.get("open_auto"))
    if 0 < open_h < 1 or open_auto:
        lo, hi = bounds(obj)
        H = hi.z - lo.z
        me = obj.data
        bm = bmesh.new()
        bm.from_mesh(me)
        plane_co, plane_no = Vector((0, 0, lo.z + H * (open_h or 0.9))), Vector((0, 0, 1))
        if open_auto:
            # La "tapa" que inventa la IA: caras de arriba que miran hacia arriba. Se ajusta un plano a
            # ellas (puede estar inclinado) y se corta justo por debajo de todas.
            import numpy as np

            cap = [f for f in bm.faces if f.normal.z > 0.8 and f.calc_center_median().z > lo.z + 0.7 * H]
            if len(cap) >= 10:
                P = np.array([f.calc_center_median()[:] for f in cap])
                A = np.array([f.calc_area() for f in cap])
                cen = (P * A[:, None]).sum(0) / A.sum()
                _u, _s, vt = np.linalg.svd((P - cen) * np.sqrt(A)[:, None], full_matrices=False)
                nrm = vt[-1] if vt[-1][2] > 0 else -vt[-1]
                if nrm[2] < 0.7:  # demasiado inclinado: no parece una tapa
                    nrm = np.array([0.0, 0.0, 1.0])
                below = np.percentile((P - cen) @ nrm, 5)  # sin contar costillas o bordes sueltos
                plane_no = Vector(nrm.tolist())
                plane_co = Vector((cen + nrm * (below - 0.015 * H)).tolist())
                open_h = (plane_co.z - lo.z) / H
            else:
                open_h = 0.9
                plane_co = Vector((0, 0, lo.z + H * open_h))
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=geom, dist=size * 1e-5, plane_co=plane_co, plane_no=plane_no,
                               clear_outer=True)
        bm.to_mesh(me)
        bm.free()
        me.update()
        lo, hi = bounds(obj)
        thick = float(a.get("wall_thickness") or 0.02) * max(hi - lo)
        mod = obj.modifiers.new("pared", "SOLIDIFY")
        mod.thickness = thick
        mod.offset = -1.0  # hacia dentro: el tamaño exterior no cambia
        mod.use_even_offset = True
        mod.use_rim = True
        mod.use_rim_only = False
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        opened = (open_h, thick)

    scale = 1.0
    if a.get("pivot_base", True):
        lo, hi = bounds(obj)
        shift(obj, Vector((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z)))
        h = float(a.get("height_m") or 0)
        if h > 0:
            lo, hi = bounds(obj)
            s = h / max(1e-6, hi.z - lo.z)
            for v in obj.data.vertices:
                v.co *= s
            obj.data.update()
            scale = s
            done.append(f"escala a {h:g} m de alto")
        done.append("pivote en la base")

    if opened:
        how = "siguiendo la tapa" if open_auto else "horizontal"
        done.append(f"abierto al {opened[0]:.0%} de la altura ({how}), pared de {opened[1] * scale * 100:.1f} cm")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.shade_smooth()
    try:  # Blender 4.1+: suavizado por ángulo para no redondear bordes duros
        bpy.ops.object.shade_auto_smooth(angle=0.785)
    except Exception:  # noqa: BLE001
        pass

    lods = [obj]
    base_name = obj.name
    n_lods = max(0, min(3, int(a.get("lods", 0))))
    if n_lods:
        obj.name = f"{base_name}_LOD0"
    for i in range(n_lods):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.duplicate()
        d = bpy.context.view_layer.objects.active
        d.name = f"{base_name}_LOD{i + 1}"
        mod = d.modifiers.new("lod", "DECIMATE")
        mod.ratio = LOD_RATIOS[i]
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
        lods.append(d)

    def tris(o):
        return sum(len(p.vertices) - 2 for p in o.data.polygons)

    export_selected_glb([obj], a["output"])
    lod_files = []
    for i, d in enumerate(lods[1:], start=1):
        p = os.path.join(os.path.dirname(a["output"]), f"lod{i}.glb")
        export_selected_glb([d], p)
        lod_files.append(p)
    if a.get("fbx_output"):
        bpy.ops.object.select_all(action="DESELECT")
        for o in lods:
            o.select_set(True)
        # Un FBX con _LOD0.._LODn: Unity arma el LOD Group solo; UE5 los importa como LODs.
        c.export_fbx(a["fbx_output"], a.get("target", "ue5"), selected_only=True)
    lo, hi = bounds(obj)
    c.result(output=a["output"], steps=done, lods=[tris(o) for o in lods], lod_files=lod_files,
             size=[round(x, 4) for x in (hi - lo)])
except BaseException as exc:  # noqa: BLE001
    c.fail(exc)
