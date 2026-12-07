"""Rig para cualquier criatura: humanoide, cuadrúpedo, ave, serpiente, pez, araña, insecto, dragón.

Argumentos (JSON): input, output, fbx_output, target, species ("auto" o un tipo), flip (bool),
animations (lista de claves: idle, walk, run, jump, climb, swim, fly, crawl, flex).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import _common as c  # noqa: E402
import anim_lib  # noqa: E402
import creature_lib as cl  # noqa: E402

try:
    a = c.args()
    c.clean_scene()
    mesh = c.join_meshes(c.import_any(a["input"]))
    species = a.get("species") or "auto"
    if species not in cl.SPECIES and species != "auto":
        raise ValueError(f"Tipo de esqueleto desconocido: {species}")

    arm, roles, species = cl.build(mesh, species, bool(a.get("flip")))
    fixed = cl.bind(mesh, arm)
    unweighted = sum(1 for v in mesh.data.vertices if not any(g.weight > 1e-4 for g in v.groups))

    wanted = [k for k in (a.get("animations") or []) if k in cl.CLIPS[species]]
    if species == "humanoid":
        clips = anim_lib.add_clips(arm, wanted) if wanted else []
    else:
        clips = cl.add_clips(arm, roles, species, wanted) if wanted else []
    anims = bool(clips)

    out = a["output"]
    if out.lower().endswith(".fbx"):
        c.export_fbx(out, a.get("target", "ue5"), anims=anims)
    else:
        c.export_glb(out, anims=anims)
    if a.get("fbx_output"):
        c.export_fbx(a["fbx_output"], a.get("target", "ue5"), anims=anims)
    c.result(output=out, species=species, species_label=cl.SPECIES_LABEL[species], bones=len(arm.data.bones),
             unweighted_vertices=unweighted, fixed_by_distance=fixed, clips=clips,
             skipped=[k for k in (a.get("animations") or []) if k not in cl.CLIPS[species]])
except BaseException as exc:  # noqa: BLE001
    c.fail(exc)
