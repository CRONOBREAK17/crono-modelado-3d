"""Prueba de punta a punta en modo simulado (sin GPU ni Blender)."""
import io
import json
import os
import time

import pytest
from PIL import Image, ImageDraw


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["CRONO3D_DATA"] = str(tmp_path_factory.mktemp("data"))
    os.environ["CRONO3D_BACKEND"] = "mock"
    from fastapi.testclient import TestClient

    from server.main import app

    return TestClient(app)


def _wait(client, job_id, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            assert j["status"] == "done", j.get("error")
            return j
        time.sleep(0.1)
    raise TimeoutError(job_id)


def _png() -> bytes:
    img = Image.new("RGB", (256, 256), "white")
    ImageDraw.Draw(img).ellipse((60, 30, 196, 230), fill=(200, 60, 40))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_health(client):
    h = client.get("/health").json()
    assert h["effective"] == "mock"
    assert "image_to_3d" in h["kinds"]


def test_chain_image_remesh_export(client):
    r = client.post("/jobs", data={"kind": "image_to_3d", "params": "{}"},
                    files=[("files", ("ref.png", _png(), "image/png"))])
    job = _wait(client, r.json()["id"])
    assert job["outputs"]["mesh"].endswith("model.glb")
    faces = job["params"]["_stats"]["mesh"]["faces"]
    assert faces > 1000

    r = client.post("/jobs", data={"kind": "remesh", "params": json.dumps(
        {"source": f"{job['id']}/mesh", "target_faces": 800})})
    rem = _wait(client, r.json()["id"])
    assert rem["params"]["_stats"]["mesh"]["faces"] <= 1000

    r = client.post("/jobs", data={"kind": "export", "params": json.dumps(
        {"source": f"{rem['id']}/mesh", "formats": ["glb", "obj"], "name": "cofre"})})
    ex = _wait(client, r.json()["id"])
    assert set(ex["outputs"]) == {"glb", "obj"}
    data = client.get(f"/files/{ex['outputs']['glb']}")
    assert data.status_code == 200 and data.content[:4] == b"glTF"


def test_text_and_import(client):
    r = client.post("/jobs", data={"kind": "text_to_3d", "params": json.dumps({"prompt": "barril de madera"})})
    job = _wait(client, r.json()["id"])
    glb = client.get(f"/files/{job['outputs']['mesh']}").content
    r = client.post("/jobs", data={"kind": "import", "params": "{}"},
                    files=[("files", ("barril.glb", glb, "model/gltf-binary"))])
    imp = _wait(client, r.json()["id"])
    assert "mesh" in imp["outputs"]


def test_viewer_served(client):
    r = client.get("/viewer/")
    assert r.status_code == 200 and "loadModel" in r.text
    assert client.get("/viewer/vendor/three.module.js").status_code == 200


def test_file_traversal_blocked(client):
    assert client.get("/files/../server/main.py").status_code == 404


def test_texture_upscale_and_export(client):
    r = client.post("/jobs", data={"kind": "image_to_3d", "params": "{}"},
                    files=[("files", ("ref.png", _png(), "image/png"))])
    base = _wait(client, r.json()["id"])
    r = client.post("/jobs", data={"kind": "texture_upscale", "params": json.dumps(
        {"source": f"{base['id']}/mesh", "resolution": 2048, "metallic": 0.2})})
    up = _wait(client, r.json()["id"], timeout=180)
    assert {"tex_basecolor", "tex_normal", "tex_roughness", "tex_orm", "mesh"} <= set(up["outputs"])
    assert up["params"]["_texture_size"] == [2048, 2048]
    glb = client.get(f"/files/{up['outputs']['mesh']}").content
    import trimesh
    scene = trimesh.load(io.BytesIO(glb), file_type="glb")
    mat = list(scene.geometry.values())[0].visual.material
    assert mat.baseColorTexture.size == (2048, 2048)
    assert mat.normalTexture is not None and mat.metallicRoughnessTexture is not None

    r = client.post("/jobs", data={"kind": "export", "params": json.dumps(
        {"source": f"{up['id']}/mesh", "formats": ["glb", "obj"], "name": "cofre"})})
    ex = _wait(client, r.json()["id"])
    assert "tex_basecolor" in ex["outputs"] and any(k.startswith("obj_extra") for k in ex["outputs"])


def test_texture_upscale_needs_texture(client):
    r = client.post("/jobs", data={"kind": "text_to_3d", "params": json.dumps({"prompt": "cubo rojo"})})
    job = _wait(client, r.json()["id"])
    r = client.post("/jobs", data={"kind": "texture_upscale", "params": json.dumps({"source": f"{job['id']}/mesh"})})
    import time as _t
    for _ in range(100):
        j = client.get(f"/jobs/{r.json()['id']}").json()
        if j["status"] in ("done", "error"):
            break
        _t.sleep(0.1)
    assert j["status"] == "error" and "textura" in j["message"].lower()


def test_export_ue5_package_without_blender(client):
    r = client.post("/jobs", data={"kind": "image_to_3d", "params": "{}"},
                    files=[("files", ("ref.png", _png(), "image/png"))])
    base = _wait(client, r.json()["id"])
    r = client.post("/jobs", data={"kind": "texture_upscale", "params": json.dumps(
        {"source": f"{base['id']}/mesh", "resolution": 2048})})
    up = _wait(client, r.json()["id"], timeout=180)
    r = client.post("/jobs", data={"kind": "export", "params": json.dumps(
        {"source": f"{up['id']}/mesh", "formats": ["ue5"], "name": "cofre"})})
    ex = _wait(client, r.json()["id"])
    outs = ex["outputs"]
    assert {"ue5_mesh", "ue5_script", "ue5_tex_basecolor", "ue5_tex_normal", "ue5_tex_orm"} <= set(outs)
    from server import blender_ops
    assert outs["ue5_mesh"].endswith("cofre.fbx" if blender_ops.available() else "cofre.glb")
    script = client.get(f"/files/{outs['ue5_script']}").text
    assert 'NAME = "cofre"' in script and "__NAME__" not in script
    compile(script, "importar_cofre_ue5.py", "exec")
    # Todo el paquete en la misma carpeta (el script busca junto a sí mismo).
    assert len({o.rsplit("/", 1)[0] for k, o in outs.items() if k.startswith("ue5_")}) == 1


def test_export_blend_needs_blender(client):
    from server import blender_ops
    if blender_ops.available():
        pytest.skip("Blender instalado: se prueba aparte")
    r = client.post("/jobs", data={"kind": "text_to_3d", "params": json.dumps({"prompt": "cubo"})})
    job = _wait(client, r.json()["id"])
    r = client.post("/jobs", data={"kind": "export", "params": json.dumps(
        {"source": f"{job['id']}/mesh", "formats": ["blend"], "name": "cubo"})})
    for _ in range(100):
        j = client.get(f"/jobs/{r.json()['id']}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert j["status"] == "error" and "blender" in j["message"].lower()


def test_upres_detail_and_bake(client):
    r = client.post("/jobs", data={"kind": "image_to_3d", "params": "{}"},
                    files=[("files", ("ref.png", _png(), "image/png"))])
    base = _wait(client, r.json()["id"])
    low_faces = base["params"]["_stats"]["mesh"]["faces"]
    r = client.post("/jobs", data={"kind": "upres", "params": json.dumps(
        {"source": f"{base['id']}/mesh", "mode": "detail", "target_faces": "x16",
         "smooth": 0.3, "detail": 1.0, "bake": True, "bake_resolution": 1024})})
    up = _wait(client, r.json()["id"], timeout=300)
    st = up["params"]["_stats"]
    assert st["mesh"]["faces"] >= low_faces * 15
    assert st["low"]["faces"] == low_faces
    assert {"tex_normalbaked", "tex_displacement", "low", "mesh"} <= set(up["outputs"])
    assert up["params"]["_bake_coverage"] > 0.05
    from PIL import Image as _I
    nrm = _I.open(io.BytesIO(client.get(f"/files/{up['outputs']['tex_normalbaked']}").content))
    assert nrm.size == (1024, 1024)
    import numpy as np
    arr = np.asarray(nrm).astype(float) / 255
    assert arr[..., 2].mean() > 0.7  # mayoría mirando hacia fuera (azul)


def test_upres_ai_needs_gpu(client):
    r = client.post("/jobs", data={"kind": "text_to_3d", "params": json.dumps({"prompt": "cubo"})})
    job = _wait(client, r.json()["id"])
    r = client.post("/jobs", data={"kind": "upres", "params": json.dumps(
        {"source": f"{job['id']}/mesh", "mode": "ai"})})
    for _ in range(100):
        j = client.get(f"/jobs/{r.json()['id']}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert j["status"] == "error" and "gpu" in j["message"].lower()


def _error_of(client, kind, params):
    r = client.post("/jobs", data={"kind": kind, "params": json.dumps(params)})
    for _ in range(100):
        j = client.get(f"/jobs/{r.json()['id']}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert j["status"] == "error", j
    return j["message"].lower()


def test_rig_unirig_needs_gpu(client):
    r = client.post("/jobs", data={"kind": "text_to_3d", "params": json.dumps({"prompt": "cubo"})})
    job = _wait(client, r.json()["id"])
    msg = _error_of(client, "rig", {"source": f"{job['id']}/mesh", "method": "unirig", "animations": ["flex"]})
    assert "gpu" in msg


def test_rig_humanoid_needs_blender(client):
    from server import blender_ops
    if blender_ops.available():
        pytest.skip("Blender instalado: se prueba aparte")
    r = client.post("/jobs", data={"kind": "text_to_3d", "params": json.dumps({"prompt": "cubo"})})
    job = _wait(client, r.json()["id"])
    msg = _error_of(client, "rig", {"source": f"{job['id']}/mesh", "animations": ["idle", "walk"]})
    assert "blender" in msg


def test_anim_lib_poses_are_well_formed():
    """Las funciones de pose se prueban sin Blender, con un mathutils mínimo."""
    import importlib.util
    import math
    import sys
    import types

    class Vec(tuple):
        def __new__(cls, v):
            return super().__new__(cls, v)

    class Quat:
        def __init__(self, axis=None, ang=0.0):
            if axis is None:
                self.q = (1.0, 0.0, 0.0, 0.0)
            else:
                s = math.sin(ang / 2)
                self.q = (math.cos(ang / 2), axis[0] * s, axis[1] * s, axis[2] * s)

        def __matmul__(self, o):
            w1, x1, y1, z1 = self.q
            w2, x2, y2, z2 = o.q
            r = Quat()
            r.q = (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                   w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)
            return r

    fake_math = types.ModuleType("mathutils")
    fake_math.Vector, fake_math.Quaternion, fake_math.Matrix = Vec, Quat, object
    sys.modules.setdefault("bpy", types.ModuleType("bpy"))
    sys.modules["mathutils"] = fake_math
    try:
        spec = importlib.util.spec_from_file_location("anim_lib", "server/blender_scripts/anim_lib.py")
        lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
        for name, (fn, secs) in lib.CLIPS.items():
            assert secs > 0
            for i in range(25):
                pose, root = fn(i / 24)
                assert set(pose) <= set(lib.HUMANOID), name
                assert len(root) == 3
                for q in pose.values():
                    assert abs(sum(c * c for c in q.q) - 1) < 1e-6, name  # rotaciones unitarias
            # En bucle: la pose de t=0 y t=1 coinciden.
            a, _ = fn(0.0)
            b, _ = fn(1.0)
            for k in a:
                assert max(abs(x - y) for x, y in zip(a[k].q, b[k].q)) < 1e-6 or \
                    max(abs(x + y) for x, y in zip(a[k].q, b[k].q)) < 1e-6, (name, k)
    finally:
        sys.modules.pop("mathutils", None)
        if isinstance(sys.modules.get("bpy"), types.ModuleType) and not hasattr(sys.modules["bpy"], "data"):
            sys.modules.pop("bpy", None)


def test_rig_with_animations_blender(client):
    from server import blender_ops
    if not blender_ops.available():
        pytest.skip("Sin Blender")
    import trimesh
    parts = [trimesh.creation.box((0.4, 0.9, 0.25)).apply_translation([0, 1.2, 0]),
             trimesh.creation.icosphere(2, 0.13).apply_translation([0, 1.8, 0]),
             trimesh.creation.box((1.6, 0.12, 0.12)).apply_translation([0, 1.55, 0]),
             trimesh.creation.box((0.12, 0.8, 0.12)).apply_translation([0.1, 0.4, 0]),
             trimesh.creation.box((0.12, 0.8, 0.12)).apply_translation([-0.1, 0.4, 0])]
    buf = io.BytesIO()
    trimesh.util.concatenate(parts).export(buf, file_type="glb")
    r = client.post("/jobs", data={"kind": "rig", "params": json.dumps({"animations": ["idle", "walk", "flex"]})},
                    files=[("files", ("hum.glb", buf.getvalue(), "model/gltf-binary"))])
    j = _wait(client, r.json()["id"], timeout=300)
    assert "fbx" in j["outputs"]
    glb = client.get(f"/files/{j['outputs']['mesh']}").content
    length = int.from_bytes(glb[12:16], "little")
    names = {a["name"] for a in json.loads(glb[20:20 + length]).get("animations", [])}
    assert {"Idle", "Caminar", "Prueba de pesos"} <= names


def _creature(kind: str) -> bytes:
    import numpy as np
    import trimesh

    def cap(a, b, r):
        a, b = np.array(a, float), np.array(b, float)
        c = trimesh.creation.capsule(height=np.linalg.norm(b - a), radius=r, count=[12, 12])
        c.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], b - a))
        c.apply_translation((a + b) / 2)
        return c

    if kind == "quadruped":
        parts = [cap([-0.45, 0.55, 0], [0.4, 0.6, 0], 0.17), cap([0.4, 0.6, 0], [0.6, 0.85, 0], 0.08),
                 trimesh.creation.icosphere(2, 0.13).apply_translation([0.68, 0.9, 0]),
                 cap([-0.45, 0.6, 0], [-0.85, 0.75, 0], 0.04)]
        parts += [cap([x, 0.5, z], [x, 0.04, z], 0.055) for x in (-0.38, 0.35) for z in (-0.12, 0.12)]
    elif kind == "snake":
        parts = [cap([x, 0.05, 0.15 * np.sin(2 * x)], [x + 0.2, 0.05, 0.15 * np.sin(2 * x + 0.4)], 0.05)
                 for x in np.arange(-1.5, 1.5, 0.2)]
    else:  # spider
        parts = [trimesh.creation.icosphere(2, 0.22).apply_translation([-0.25, 0.3, 0]),
                 trimesh.creation.icosphere(2, 0.13).apply_translation([0.1, 0.25, 0])]
        for i, x in enumerate((0.0, 0.07, 0.14, 0.21)):
            for sd in (1, -1):
                knee = [x + (i - 1.5) * 0.12, 0.55, sd * 0.35]
                parts += [cap([x, 0.25, sd * 0.08], knee, 0.02),
                          cap(knee, [x + (i - 1.5) * 0.25, 0.01, sd * 0.6], 0.018)]
    m = trimesh.util.concatenate(parts)
    buf = io.BytesIO()
    trimesh.Trimesh(m.vertices, m.faces).export(buf, file_type="glb")
    return buf.getvalue()


@pytest.mark.parametrize("kind,clip", [("quadruped", "Correr"), ("snake", "Reptar"), ("spider", "Caminar")])
def test_rig_creatures_auto(client, kind, clip):
    from server import blender_ops
    if not blender_ops.available():
        pytest.skip("Sin Blender")
    r = client.post("/jobs", data={"kind": "rig", "params": json.dumps(
        {"species": "auto", "animations": ["idle", "walk", "run", "crawl", "flex"]})},
        files=[("files", (f"{kind}.glb", _creature(kind), "model/gltf-binary"))])
    j = _wait(client, r.json()["id"], timeout=300)
    assert j["params"]["_species"] == kind
    glb = client.get(f"/files/{j['outputs']['mesh']}").content
    length = int.from_bytes(glb[12:16], "little")
    names = {a["name"] for a in json.loads(glb[20:20 + length]).get("animations", [])}
    assert clip in names and "Prueba de pesos" in names
