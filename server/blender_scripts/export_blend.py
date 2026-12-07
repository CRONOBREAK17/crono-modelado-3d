"""blender --background --python export_blend.py -- '{"input": ..., "output": ..., "name": ..., "textures": {...}}'

Guarda un .blend listo para abrir: malla unida, material PBR y texturas empaquetadas dentro del archivo.
Si se pasan los PNG de "Mejorar textura" (basecolor, normal, orm), el material se arma con ellos
a calidad completa en lugar de las versiones JPEG del GLB.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import bpy  # type: ignore  # noqa: E402

import _common as c  # noqa: E402


def load_image(path: str, color: bool):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = "sRGB" if color else "Non-Color"
    return img


def pbr_material(name: str, tex: dict):
    mat = bpy.data.materials.new(f"M_{name}")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    links = nt.links

    def node(kind, x, y):
        n = nt.nodes.new(kind)
        n.location = (x, y)
        return n

    if tex.get("basecolor"):
        n = node("ShaderNodeTexImage", -700, 300)
        n.image = load_image(tex["basecolor"], True)
        links.new(n.outputs["Color"], bsdf.inputs["Base Color"])
    if tex.get("normal"):
        n = node("ShaderNodeTexImage", -700, -350)
        n.image = load_image(tex["normal"], False)
        nm = node("ShaderNodeNormalMap", -350, -350)  # OpenGL (+Y), lo que espera Blender
        links.new(n.outputs["Color"], nm.inputs["Color"])
        links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if tex.get("orm"):
        n = node("ShaderNodeTexImage", -700, 0)
        n.image = load_image(tex["orm"], False)
        sep = node("ShaderNodeSeparateColor", -350, 0)
        links.new(n.outputs["Color"], sep.inputs["Color"])
        links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    return mat


try:
    a = c.args()
    name = a.get("name") or "modelo"
    c.clean_scene()
    objs = c.import_any(a["input"])
    rigs = [o for o in objs if o.type == "ARMATURE"]
    if rigs:
        # Con esqueleto no se une nada: se conserva la jerarquía tal cual.
        obj = next(o for o in objs if o.type == "MESH")
    else:
        obj = c.join_meshes(objs)
        for o in [o for o in bpy.data.objects if o.type == "EMPTY"]:
            bpy.data.objects.remove(o, do_unlink=True)
    obj.name = name
    obj.data.name = f"{name}_mesh"

    tex = {k: v for k, v in (a.get("textures") or {}).items() if v and os.path.exists(v)}
    if tex:
        mat = pbr_material(name, tex)
        for m in [o for o in bpy.data.objects if o.type == "MESH"]:
            m.data.materials.clear()
            m.data.materials.append(mat)

    # Vista lista para trabajar: sombreado con material y cámara mirando al modelo.
    for area in getattr(bpy.context.screen, "areas", []) or []:
        if area.type == "VIEW_3D":
            area.spaces[0].shading.type = "MATERIAL"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=a["output"], compress=True)
    c.result(output=a["output"], packed_images=len(bpy.data.images), material=bool(tex))
except BaseException as exc:  # noqa: BLE001
    c.fail(exc)
