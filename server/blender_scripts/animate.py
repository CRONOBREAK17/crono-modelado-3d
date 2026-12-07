"""Añade animaciones de prueba a un modelo YA riggeado (por ejemplo, la salida de UniRig).

Si el esqueleto usa los nombres humanoides de CRONO se aplican los clips pedidos
(idle, caminar…); con cualquier otro esqueleto solo "Prueba de pesos" (flex).
Exporta GLB con todas las animaciones y, si se pide, FBX para Unreal/Blender.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import bpy  # type: ignore  # noqa: E402

import _common as c  # noqa: E402
import anim_lib  # noqa: E402

try:
    a = c.args()
    c.clean_scene()
    objs = c.import_any(a["input"])
    arms = [o for o in objs if o.type == "ARMATURE"]
    if not arms:
        raise ValueError("El modelo no tiene esqueleto: ríggealo primero")
    arm = max(arms, key=lambda o: len(o.data.bones))
    wanted = list(a.get("animations") or ["flex"])
    if not anim_lib.is_humanoid(arm) and "flex" not in wanted:
        wanted.append("flex")
    clips = anim_lib.add_clips(arm, wanted)
    c.export_glb(a["output"], anims=bool(clips))
    if a.get("fbx_output"):
        c.export_fbx(a["fbx_output"], a.get("target", "ue5"), anims=bool(clips))
    c.result(output=a["output"], bones=len(arm.data.bones), clips=clips,
             humanoid=anim_lib.is_humanoid(arm))
except BaseException as exc:  # noqa: BLE001
    c.fail(exc)
