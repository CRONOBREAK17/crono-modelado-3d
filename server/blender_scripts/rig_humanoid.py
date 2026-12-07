"""Auto-rig humanoide básico.

Crea un esqueleto con nombres al estilo del maniquí de UE5 (pelvis,
spine_01, upperarm_l…) ajustado a la caja del modelo y asigna pesos
automáticos. Funciona mejor con personajes en pose T o A, de frente (-Y).
Los nombres facilitan el retarget con IK Rig en UE5.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import bpy  # type: ignore  # noqa: E402
from mathutils import Vector  # type: ignore  # noqa: E402

import _common as c  # noqa: E402

# (nombre, padre, cabeza, cola) en coordenadas normalizadas:
# x: -0.5..0.5 del ancho, z: 0..1 de la altura. Lado izquierdo del personaje = +X.
BONES = [
    ("pelvis", None, (0, 0.50), (0, 0.56)),
    ("spine_01", "pelvis", (0, 0.56), (0, 0.63)),
    ("spine_02", "spine_01", (0, 0.63), (0, 0.70)),
    ("spine_03", "spine_02", (0, 0.70), (0, 0.79)),
    ("neck_01", "spine_03", (0, 0.79), (0, 0.85)),
    ("head", "neck_01", (0, 0.85), (0, 1.00)),
    ("clavicle_l", "spine_03", (0.03, 0.80), (0.10, 0.80)),
    ("upperarm_l", "clavicle_l", (0.10, 0.80), (0.24, 0.80)),
    ("lowerarm_l", "upperarm_l", (0.24, 0.80), (0.38, 0.80)),
    ("hand_l", "lowerarm_l", (0.38, 0.80), (0.46, 0.80)),
    ("clavicle_r", "spine_03", (-0.03, 0.80), (-0.10, 0.80)),
    ("upperarm_r", "clavicle_r", (-0.10, 0.80), (-0.24, 0.80)),
    ("lowerarm_r", "upperarm_r", (-0.24, 0.80), (-0.38, 0.80)),
    ("hand_r", "lowerarm_r", (-0.38, 0.80), (-0.46, 0.80)),
    ("thigh_l", "pelvis", (0.06, 0.50), (0.06, 0.27)),
    ("calf_l", "thigh_l", (0.06, 0.27), (0.06, 0.05)),
    ("foot_l", "calf_l", (0.06, 0.05), (0.06, 0.0)),
    ("thigh_r", "pelvis", (-0.06, 0.50), (-0.06, 0.27)),
    ("calf_r", "thigh_r", (-0.06, 0.27), (-0.06, 0.05)),
    ("foot_r", "calf_r", (-0.06, 0.05), (-0.06, 0.0)),
]

try:
    a = c.args()
    c.clean_scene()
    mesh = c.join_meshes(c.import_any(a["input"]))

    corners = [mesh.matrix_world @ Vector(v) for v in mesh.bound_box]
    xs = [v.x for v in corners]
    ys = [v.y for v in corners]
    zs = [v.z for v in corners]
    width = max(xs) - min(xs)
    height = max(zs) - min(zs)
    cx = (max(xs) + min(xs)) / 2
    cy = (max(ys) + min(ys)) / 2
    z0 = min(zs)

    def pos(p):
        return Vector((cx + p[0] * width, cy, z0 + p[1] * height))

    bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0))
    arm = bpy.context.object
    arm.name = "Armature"
    arm.data.name = "Armature"
    eb = arm.data.edit_bones
    for b in list(eb):
        eb.remove(b)
    created = {}
    for name, parent, head, tail in BONES:
        b = eb.new(name)
        b.head = pos(head)
        b.tail = pos(tail)
        if parent:
            b.parent = created[parent]
            b.use_connect = (created[parent].tail - b.head).length < 1e-4
        created[name] = b
    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    unweighted = sum(1 for v in mesh.data.vertices if len(v.groups) == 0)

    clips = []
    if a.get("animations"):
        import anim_lib  # noqa: E402

        clips = anim_lib.add_clips(arm, a["animations"])
    anims = bool(clips)

    out = a["output"]
    if out.lower().endswith(".fbx"):
        c.export_fbx(out, a.get("target", "ue5"), anims=anims)
    else:
        c.export_glb(out, anims=anims)
    if a.get("fbx_output"):
        c.export_fbx(a["fbx_output"], a.get("target", "ue5"), anims=anims)
    c.result(output=out, bones=len(BONES), unweighted_vertices=unweighted, clips=clips)
except BaseException as exc:  # noqa: BLE001
    c.fail(exc)
