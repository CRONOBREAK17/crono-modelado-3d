"""Low poly para el juego con texturas PBR horneadas desde el modelo detallado.

1. Toma el low poly ya reducido con UV de xatlas (lo prepara el servidor), o lo hace aquí:
   rehecho en quads (QuadriFlow) y con UV de Smart UV Project.
3. Hornea con Cycles del original a la copia: color base, normal (tangente), AO, rugosidad y metálico.
4. Exporta el low poly con un material PBR que usa esos mapas (y los PNG sueltos con nombres de UE5).

Cycles usa la GPU NVIDIA si hay (OptiX o CUDA) y si no, la CPU.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import bpy  # type: ignore  # noqa: E402

import _common as c  # noqa: E402

MAPS = ("basecolor", "normal", "ao", "roughness", "metallic")
UE_NAME = {"basecolor": "BaseColor", "normal": "Normal", "ao": "AO", "roughness": "Roughness", "metallic": "Metallic"}


def pick_device() -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                return f"GPU ({kind})"
    except Exception:  # noqa: BLE001
        pass
    scene.cycles.device = "CPU"
    return "CPU"


def new_image(name: str, res: int, data: bool):
    img = bpy.data.images.new(name, res, res, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color" if data else "sRGB"
    img.generated_color = (0.5, 0.5, 1.0, 1.0) if name.endswith("normal") else (0.0, 0.0, 0.0, 1.0)
    return img


def make_low(high, target: int, quads: bool):
    bpy.ops.object.select_all(action="DESELECT")
    high.select_set(True)
    bpy.context.view_layer.objects.active = high
    bpy.ops.object.duplicate()
    low = bpy.context.view_layer.objects.active
    low.name = "Low"
    low.data.materials.clear()
    if quads:
        low.data.remesh_voxel_size = max(low.dimensions) / 256
        bpy.ops.object.voxel_remesh()
        bpy.ops.object.quadriflow_remesh(target_faces=target, use_preserve_sharp=True,
                                         use_preserve_boundary=True, smooth_normals=False, mode="FACES")
    else:
        n = len(low.data.polygons)
        if n > target:
            mod = low.modifiers.new("dec", "DECIMATE")
            mod.ratio = target / n
            mod.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier=mod.name)
    # UV nuevas
    while low.data.uv_layers:
        low.data.uv_layers.remove(low.data.uv_layers[0])
    low.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.004, area_weight=0.0, scale_to_bounds=False)
    try:
        bpy.ops.uv.pack_islands(margin=0.004, rotate=True)
    except Exception:  # noqa: BLE001
        pass
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.shade_smooth()
    return low


def principled(mat):
    return next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if mat and mat.use_nodes else None


def metallic_as_emission(high):
    """Para hornear el metálico: cada material del original emite su valor de metálico."""
    undo = []
    for slot in high.material_slots:
        mat = slot.material
        bsdf = principled(mat)
        if bsdf is None:
            continue
        nt = mat.node_tree
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        if out is None:
            continue
        old = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
        em = nt.nodes.new("ShaderNodeEmission")
        m = bsdf.inputs["Metallic"]
        if m.links:
            nt.links.new(m.links[0].from_socket, em.inputs["Color"])
        else:
            v = m.default_value
            em.inputs["Color"].default_value = (v, v, v, 1.0)
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        undo.append((nt, em, out, old))
    return undo


def restore(undo):
    for nt, em, out, old in undo:
        nt.nodes.remove(em)
        if old is not None:
            nt.links.new(old, out.inputs["Surface"])


try:
    a = c.args()
    c.clean_scene()
    high = c.join_meshes(c.import_any(a["input"]))
    res = int(a.get("resolution", 2048))
    name = a.get("name") or "Modelo"
    device = pick_device()
    scene = bpy.context.scene
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False

    if a.get("low"):  # low poly ya reducido y con UV (xatlas) desde el servidor
        low = c.join_meshes(c.import_any(a["low"]))
        low.name = "Low"
        low.data.materials.clear()
        bpy.ops.object.shade_smooth()
    else:
        low = make_low(high, int(a.get("target_faces", 10000)), bool(a.get("quads")))
    size = max(high.dimensions)

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    low.data.materials.append(mat)
    nt = mat.node_tree
    bsdf = principled(mat)
    imgs, nodes = {}, {}
    wanted = [m for m in MAPS if m in (a.get("maps") or MAPS)] or ["basecolor"]
    for i, m in enumerate(wanted):
        imgs[m] = new_image(f"T_{name}_{UE_NAME[m]}", res, data=m != "basecolor")
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = imgs[m]
        n.location = (-700, 300 - 280 * i)
        nodes[m] = n

    bake = dict(use_selected_to_active=True, cage_extrusion=size * float(a.get("cage", 0.01)),
                max_ray_distance=size * 0.05, margin=max(4, res // 128), margin_type="EXTEND")

    def run(kind: str, m: str, **kw):
        for n in nodes.values():
            n.select = False
        nodes[m].select = True
        nt.nodes.active = nodes[m]
        bpy.ops.object.select_all(action="DESELECT")
        high.select_set(True)
        low.select_set(True)
        bpy.context.view_layer.objects.active = low
        bpy.ops.object.bake(type=kind, **bake, **kw)
        print(f"horneado {m}", flush=True)

    if "basecolor" in nodes:
        run("DIFFUSE", "basecolor", pass_filter={"COLOR"})
    if "normal" in nodes:
        run("NORMAL", "normal", normal_space="TANGENT")
    if "roughness" in nodes:
        run("ROUGHNESS", "roughness")
    if "metallic" in nodes:
        undo = metallic_as_emission(high)
        run("EMIT", "metallic")
        restore(undo)
    if "ao" in nodes:
        scene.cycles.samples = int(a.get("ao_samples", 32))
        run("AO", "ao")
        scene.cycles.samples = 1

    # Material final del low poly
    L = nt.links
    if "basecolor" in nodes:
        L.new(nodes["basecolor"].outputs["Color"], bsdf.inputs["Base Color"])
    if "roughness" in nodes:
        L.new(nodes["roughness"].outputs["Color"], bsdf.inputs["Roughness"])
    if "metallic" in nodes:
        L.new(nodes["metallic"].outputs["Color"], bsdf.inputs["Metallic"])
    if "normal" in nodes:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        L.new(nodes["normal"].outputs["Color"], nm.inputs["Color"])
        L.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if "ao" in nodes:  # el exportador de glTF lee la oclusión de este grupo
        grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        grp.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        gn = nt.nodes.new("ShaderNodeGroup")
        gn.node_tree = grp
        L.new(nodes["ao"].outputs["Color"], gn.inputs["Occlusion"])

    texdir = a["texture_dir"]
    os.makedirs(texdir, exist_ok=True)
    files = {}
    for m, img in imgs.items():
        p = os.path.join(texdir, f"T_{UE_NAME[m]}_{res // 1024}k.png")  # la exportación antepone el nombre
        img.filepath_raw = p
        img.file_format = "PNG"
        img.save()
        files[m] = p

    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.export_scene.gltf(filepath=a["output"], export_format="GLB", export_yup=True, use_selection=True)
    if a.get("fbx_output"):
        c.export_fbx(a["fbx_output"], a.get("target", "ue5"), selected_only=True)
    tris = sum(len(p.vertices) - 2 for p in low.data.polygons)
    c.result(output=a["output"], device=device, triangles=tris, faces=len(low.data.polygons), maps=files)
except BaseException as exc:  # noqa: BLE001
    c.fail(exc)
