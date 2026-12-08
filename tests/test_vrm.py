"""Conversión GLB con esqueleto -> VRM 0.x (server/vrm.py) sobre un GLB sintético mínimo."""
import numpy as np

from server import vrm

BONES = ["hips", "spine", "chest", "neck", "head", "leftUpperArm", "rightUpperArm", "leftLowerArm",
         "rightLowerArm", "leftHand", "rightHand", "leftUpperLeg", "rightUpperLeg", "leftLowerLeg",
         "rightLowerLeg", "leftFoot", "rightFoot"]


def _make_glb(path):
    gltf = {"asset": {"version": "2.0"}, "nodes": [], "meshes": [], "accessors": [], "bufferViews": [],
            "skins": [], "materials": [{"name": "piel"}], "scenes": [{"nodes": [0]}]}
    binc = bytearray()
    # Esqueleto: armadura con rotación (debe desaparecer) y huesos en cadena desde hips.
    gltf["nodes"].append({"name": "Armature", "rotation": [0, 0.7071068, 0, 0.7071068], "children": []})
    for k, b in enumerate(BONES):
        gltf["nodes"].append({"name": b, "translation": [0.0, 0.1, 0.0] if k else [0.0, 1.0, 0.0]})
    for k in range(1, len(BONES)):
        gltf["nodes"][k].setdefault("children", []).append(k + 1)
    gltf["nodes"][0]["children"] = [1]
    head = 1 + BONES.index("head")
    hair = len(gltf["nodes"])
    gltf["nodes"].append({"name": "hair_0_0", "translation": [0.0, 0.05, -0.05]})
    gltf["nodes"][head]["children"] = gltf["nodes"][head].get("children", []) + [hair]
    pos = np.array([[0.1, 1.5, 0.2], [-0.1, 1.5, 0.2], [0.0, 1.7, 0.0]])
    tgt = np.array([[0.0, 0.0, 0.01], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    a_pos = vrm.add_acc(gltf, binc, pos, "VEC3")
    gltf["accessors"][a_pos]["min"] = pos.min(0).tolist()
    gltf["accessors"][a_pos]["max"] = pos.max(0).tolist()
    a_tgt = vrm.add_acc(gltf, binc, tgt, "VEC3")
    gltf["meshes"].append({"name": "Body", "extras": {"targetNames": ["A", "Blink", "Surprised"]},
                           "primitives": [{"attributes": {"POSITION": a_pos},
                                           "targets": [{"POSITION": a_tgt}] * 3}]})
    mesh_node = len(gltf["nodes"])
    gltf["nodes"].append({"name": "Body", "mesh": 0, "skin": 0, "translation": [0, 0, 0]})
    gltf["scenes"][0]["nodes"].append(mesh_node)
    gltf["skins"].append({"joints": list(range(1, len(BONES) + 1)) + [hair]})
    vrm.write_glb(path, gltf, binc)


def test_convert_vrm(tmp_path):
    src, dst = tmp_path / "a.glb", tmp_path / "a.vrm"
    _make_glb(src)
    W0, _ = vrm.world_matrices(vrm.read_glb(src)[0])
    info = vrm.convert(src, dst, meta={"title": "Prueba", "author": "yo"}, hair_chains=[["hair_0_0"]])
    assert info["bones"] == len(BONES)
    assert info["hair_chains"] == 1
    assert info["expressions"] == ["A", "Blink", "Surprised"]

    gltf, binc = vrm.read_glb(dst)
    # Huesos sólo con traslación y misma posición que antes girada 180° en Y.
    for n in gltf["nodes"]:
        assert "rotation" not in n and "scale" not in n and "matrix" not in n
    W1, _ = vrm.world_matrices(gltf)
    for i, n in enumerate(gltf["nodes"]):
        if "mesh" in n:
            continue
        np.testing.assert_allclose(W1[i][:3, 3], W0[i][:3, 3] * [-1, 1, -1], atol=1e-6)
    # Vértices y shape keys girados.
    p = vrm.get_acc(gltf, binc, gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    np.testing.assert_allclose(p[0], [-0.1, 1.5, -0.2], atol=1e-6)
    t = vrm.get_acc(gltf, binc, gltf["meshes"][0]["primitives"][0]["targets"][0]["POSITION"])
    np.testing.assert_allclose(t[0], [0, 0, -0.01], atol=1e-6)
    # Matrices de enlace = -posición del hueso.
    ibm = vrm.get_acc(gltf, binc, gltf["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4)
    j0 = gltf["skins"][0]["joints"][0]
    np.testing.assert_allclose(ibm[0].T[:3, 3], -W1[j0][:3, 3], atol=1e-6)

    ext = gltf["extensions"]["VRM"]
    assert "VRM" in gltf["extensionsUsed"]
    assert ext["meta"]["title"] == "Prueba"
    presets = {g["name"]: g["presetName"] for g in ext["blendShapeMaster"]["blendShapeGroups"]}
    assert presets["A"] == "a" and presets["Blink"] == "blink" and presets["Surprised"] == "unknown"
    assert {b["bone"] for b in ext["humanoid"]["humanBones"]} == set(BONES)
    bg = ext["secondaryAnimation"]["boneGroups"]
    assert len(bg) == 1 and bg[0]["bones"] == [len(BONES) + 1]
    assert len(ext["materialProperties"]) == 1


def test_missing_bones(tmp_path):
    src = tmp_path / "b.glb"
    vrm.write_glb(src, {"asset": {"version": "2.0"}, "nodes": [{"name": "hips"}], "meshes": [],
                        "accessors": [], "bufferViews": []}, bytearray())
    import pytest
    with pytest.raises(ValueError, match="Faltan huesos"):
        vrm.convert(src, tmp_path / "b.vrm")


def test_vtuber_job_registered():
    from server import pipelines
    assert pipelines.RUNNERS["vtuber"] is pipelines.vtuber
