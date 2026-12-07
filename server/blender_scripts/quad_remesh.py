"""Retopología a quads con QuadriFlow de Blender.

Pasa primero por remesh voxel para cerrar la malla (QuadriFlow necesita
malla manifold). Las UV/textura originales se pierden: después hay que
re-texturizar o hornear.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import bpy  # type: ignore  # noqa: E402

import _common as c  # noqa: E402

try:
    a = c.args()
    c.clean_scene()
    obj = c.join_meshes(c.import_any(a["input"]))
    dims = obj.dimensions
    voxel = max(dims) / float(a.get("voxel_divisions", 256))

    obj.data.remesh_voxel_size = voxel
    bpy.ops.object.voxel_remesh()

    bpy.ops.object.quadriflow_remesh(
        target_faces=int(a.get("target_faces", 8000)),
        use_preserve_sharp=True,
        use_preserve_boundary=True,
        use_mesh_symmetry=bool(a.get("symmetry", False)),
        smooth_normals=False,
        mode="FACES",
    )
    bpy.ops.object.shade_smooth()
    faces = len(obj.data.polygons)
    c.export_glb(a["output"])
    c.result(output=a["output"], faces=faces)
except BaseException as exc:  # noqa: BLE001
    c.fail(exc)
