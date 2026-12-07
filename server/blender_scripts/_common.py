"""Helpers para scripts que corren DENTRO de Blender (bpy)."""
import json
import sys
import traceback

import bpy  # type: ignore


def args() -> dict:
    argv = sys.argv
    return json.loads(argv[argv.index("--") + 1]) if "--" in argv else {}


def result(**data) -> None:
    print("CRONO3D_RESULT " + json.dumps({"ok": True, **data}), flush=True)


def fail(exc: BaseException) -> None:
    traceback.print_exc()
    print("CRONO3D_RESULT " + json.dumps({"ok": False, "error": str(exc)}), flush=True)
    sys.exit(1)


def clean_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_any(path: str) -> list:
    before = set(bpy.data.objects)
    low = path.lower()
    if low.endswith((".glb", ".gltf")):
        bpy.ops.import_scene.gltf(filepath=path)
    elif low.endswith(".obj"):
        bpy.ops.wm.obj_import(filepath=path)
    elif low.endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=path)
    elif low.endswith(".ply"):
        bpy.ops.wm.ply_import(filepath=path)
    else:
        raise ValueError(f"Formato no soportado: {path}")
    return [o for o in bpy.data.objects if o not in before]


def join_meshes(objs: list):
    meshes = [o for o in objs if o.type == "MESH"]
    if not meshes:
        raise ValueError("El archivo no contiene mallas")
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    # Quitar padres vacíos del glTF conservando la transformación.
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return obj


def export_fbx(path: str, target: str = "ue5", selected_only: bool = False, embed: bool = True,
               anims: bool = False) -> None:
    """FBX con ajustes probados para Unreal Engine 5 y Blender."""
    bpy.ops.export_scene.fbx(
        filepath=path,
        use_selection=selected_only,
        apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_UNITS" if target == "ue5" else "FBX_SCALE_NONE",
        axis_forward="-Y" if target == "ue5" else "-Z",
        axis_up="Z" if target == "ue5" else "Y",
        mesh_smooth_type="FACE",
        use_tspace=True,
        add_leaf_bones=False,
        primary_bone_axis="Y",
        secondary_bone_axis="X",
        bake_anim=anims,
        bake_anim_use_all_actions=anims,
        bake_anim_use_nla_strips=False,
        bake_anim_force_startend_keying=True,
        path_mode="COPY" if embed else "AUTO",
        embed_textures=embed,
    )


def export_glb(path: str, anims: bool = False) -> None:
    kw = {"export_animations": True, "export_animation_mode": "ACTIONS", "export_force_sampling": True} if anims else {}
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_yup=True, **kw)
