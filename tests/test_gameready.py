"""Game-ready (abrir/vaciar, LODs) y horneado PBR a low poly, con Blender de verdad."""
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

    from server import blender_ops
    from server.main import app

    if not blender_ops.available():
        pytest.skip("Sin Blender")
    return TestClient(app)


def _wait(client, job_id, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            assert j["status"] == "done", j.get("error")
            return j
        time.sleep(0.2)
    raise TimeoutError(job_id)


def _glb_json(client, rel):
    glb = client.get(f"/files/{rel}").content
    n = int.from_bytes(glb[12:16], "little")
    return json.loads(glb[20:20 + n])


@pytest.fixture(scope="module")
def model(client):
    img = Image.new("RGB", (256, 256), "white")
    ImageDraw.Draw(img).rectangle((70, 30, 186, 230), fill=(30, 80, 220))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    r = client.post("/jobs", data={"kind": "image_to_3d", "params": "{}"},
                    files=[("files", ("bote.png", buf.getvalue(), "image/png"))])
    return _wait(client, r.json()["id"])["id"]


def test_gameready_open_and_lods(client, model):
    params = {"source": f"{model}/mesh", "name": "Bote", "open_height": 0.9, "wall_thickness": 0.03,
              "height_m": 0.8, "lods": 2}
    j = _wait(client, client.post("/jobs", data={"kind": "gameready", "params": json.dumps(params)}).json()["id"])
    assert {"mesh", "lod1", "lod2", "fbx"} <= set(j["outputs"])
    tris = j["params"]["_lod_triangles"]
    assert len(tris) == 3 and tris[0] > tris[1] > tris[2]
    lo, hi = j["params"]["_stats"]["mesh"]["bounds"]
    assert abs((hi[1] - lo[1]) - 0.8) < 0.02  # alto real (Y arriba en glTF)
    assert abs(lo[1]) < 1e-3  # pivote en la base
    assert "abierto" in j["message"]


def test_gameready_open_auto(client, model):
    params = {"source": f"{model}/mesh", "open_auto": True, "lods": 0}
    j = _wait(client, client.post("/jobs", data={"kind": "gameready", "params": json.dumps(params)}).json()["id"])
    assert "siguiendo la tapa" in j["message"]


def test_bake_low_poly(client, model):
    params = {"source": f"{model}/mesh", "target_faces": 1500, "resolution": 512, "name": "Bote",
              "maps": ["basecolor", "normal", "roughness"]}
    j = _wait(client, client.post("/jobs", data={"kind": "bake", "params": json.dumps(params)}).json()["id"])
    assert {"mesh", "fbx", "tex_basecolor", "tex_normal", "tex_roughness"} <= set(j["outputs"])
    assert j["params"]["_stats"]["mesh"]["faces"] <= 1600
    mat = _glb_json(client, j["outputs"]["mesh"])["materials"][0]
    assert "normalTexture" in mat and "baseColorTexture" in mat["pbrMetallicRoughness"]
    # El color horneado no puede quedar vacío (negro): el modelo es azul.
    img = Image.open(io.BytesIO(client.get(f"/files/{j['outputs']['tex_basecolor']}").content)).convert("RGB")
    px = [p for p in img.get_flattened_data() if sum(p) > 30]
    assert len(px) > 0.3 * img.width * img.height
    assert sum(p[2] for p in px) > sum(p[0] for p in px)


def test_parts_separates_and_removes(client):
    import trimesh

    # Un bote (cilindro) con una tapa pegada de lado: dos piezas unidas por un pliegue marcado.
    body = trimesh.creation.cylinder(0.4, 1.0, sections=48)
    lid = trimesh.creation.cylinder(0.42, 0.05, sections=48)
    lid.apply_transform(trimesh.transformations.rotation_matrix(1.3, [1, 0, 0]))
    lid.apply_translation([0, -0.5, 0.1])
    both = trimesh.boolean.union([body, lid]) if trimesh.boolean.engines_available else trimesh.util.concatenate([body, lid])
    buf = io.BytesIO()
    both.export(buf, file_type="glb")
    up = [("files", ("bote.glb", buf.getvalue(), "model/gltf-binary"))]
    j = _wait(client, client.post("/jobs", data={"kind": "parts", "params": json.dumps({"parts": 2})}, files=up).json()["id"])
    assert {"mesh", "preview", "part_1", "part_2"} <= set(j["outputs"])
    info = j["params"]["_parts"]
    assert len(info) == 2 and info[0]["area_pct"] > info[1]["area_pct"]
    j2 = _wait(client, client.post("/jobs", data={"kind": "parts", "params": json.dumps({"parts": 2, "remove": [2]})},
                                   files=up).json()["id"])
    assert "part_2" not in j2["outputs"] and len(j2["params"]["_parts"]) == 1


def test_bake_orm_and_export_names(client, model):
    params = {"source": f"{model}/mesh", "target_faces": 800, "resolution": 512, "maps": ["basecolor", "ao", "roughness"]}
    b = _wait(client, client.post("/jobs", data={"kind": "bake", "params": json.dumps(params)}).json()["id"])
    assert "tex_orm" in b["outputs"]
    e = _wait(client, client.post("/jobs", data={"kind": "export", "params": json.dumps(
        {"source": f"{b['id']}/mesh", "formats": ["glb"], "name": "Bote"})}).json()["id"])
    assert {"tex_basecolor", "tex_orm", "tex_roughness", "tex_ao"} <= set(e["outputs"])
