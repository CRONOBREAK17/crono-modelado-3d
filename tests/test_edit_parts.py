"""Editar en el visor (forma + pintura → versión nueva) y completar piezas."""
import io
import json

import numpy as np
import trimesh
from PIL import Image


class _J:
    params = {}


def _ctx(d):
    class Ctx:
        dir = d
        job = _J()
        outputs = {}

        def progress(self, *_):
            pass

        def add_output(self, n, p):
            self.outputs[n] = p

    return Ctx()


def _textured_box(path):
    box = trimesh.creation.box((1, 1, 1))
    uv = np.c_[(box.vertices[:, 0] + 0.5), (box.vertices[:, 1] + 0.5)]
    img = Image.new("RGB", (64, 64), (0, 0, 255))
    box.visual = trimesh.visual.TextureVisuals(uv=uv, image=img)
    box.export(str(path))
    return box


def test_edit_job_moves_vertices_and_paints(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from server import config, main, pipelines, vrm

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    src = tmp_path / "in.glb"
    _textured_box(src)
    gltf, binc = vrm.read_glb(src)
    prim = gltf["meshes"][0]["primitives"][0]
    pos = vrm.get_acc(gltf, binc, prim["attributes"]["POSITION"]).astype(np.float32)
    pos[:, 1] += 0.25  # sube todo
    layer = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    layer.paste((255, 0, 0, 255), (0, 0, 16, 32))  # mitad izquierda pintada de rojo
    buf = io.BytesIO()
    layer.save(buf, "PNG")
    man = {"meshes": [{"mesh": 0, "primitive": 0, "count": len(pos), "pos": "pos_0.bin", "nor": "nor_0.bin"}],
           "textures": [{"texture": 0, "layer": "paint_0.png"}]}
    files = [("files", ("pos_0.bin", pos.tobytes())), ("files", ("nor_0.bin", np.zeros_like(pos).tobytes())),
             ("files", ("paint_0.png", buf.getvalue()))]
    r = TestClient(main.app).post("/edits", data={"manifest": json.dumps(man)}, files=files)
    assert r.status_code == 200
    out_dir = tmp_path / "job"
    out_dir.mkdir()
    (out_dir / "in.glb").write_bytes(src.read_bytes())
    ctx = _ctx(out_dir)
    pipelines.edit_model(ctx, {"input": "in.glb", "edit": r.json()["id"]})
    g2, b2 = vrm.read_glb(ctx.outputs["mesh"])
    p2 = g2["meshes"][0]["primitives"][0]
    np.testing.assert_allclose(vrm.get_acc(g2, b2, p2["attributes"]["POSITION"]), pos, atol=1e-6)
    assert len(g2["images"]) == 1  # la textura vieja ya no va dentro del archivo
    im = g2["images"][0]
    bv = g2["bufferViews"][im["bufferView"]]
    tex = Image.open(io.BytesIO(bytes(b2[bv["byteOffset"]: bv["byteOffset"] + bv["byteLength"]]))).convert("RGB")
    assert tex.size == (64, 64)  # conserva la resolución original
    assert tex.getpixel((5, 30)) == (255, 0, 0) and tex.getpixel((60, 30)) == (0, 0, 255)
    assert len(b2) < len(binc) + 64 * 64 * 4 + len(pos) * 12 * 2 + 4096


def test_edit_rejects_other_model(tmp_path, monkeypatch):
    import pytest

    from server import config, pipelines

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    d = config.DATA_DIR / "edits" / "abcdef123456"
    d.mkdir(parents=True)
    (d / "pos_0.bin").write_bytes(np.zeros((3, 3), np.float32).tobytes())
    (d / "nor_0.bin").write_bytes(np.zeros((3, 3), np.float32).tobytes())
    (d / "manifest.json").write_text(json.dumps({"meshes": [{"mesh": 0, "pos": "pos_0.bin", "nor": "nor_0.bin"}]}))
    _textured_box(tmp_path / "in.glb")
    with pytest.raises(ValueError, match="no corresponde"):
        pipelines.edit_model(_ctx(tmp_path), {"input": "in.glb", "edit": "abcdef123456"})


def test_complete_parts_cpu_closes_cuts(tmp_path, monkeypatch):
    from server import pipelines

    monkeypatch.setattr(pipelines, "gpu_info", lambda: {"cuda": False})
    a = trimesh.creation.box((1, 1, 1))
    b = trimesh.creation.box((1, 1, 1))
    b.apply_translation((1, 0, 0))
    for m in (a, b):  # cada caja pierde una cara entera: el corte entre piezas
        m.update_faces(np.arange(len(m.faces)) >= 2)
    pieces, how = pipelines._complete_parts(_ctx(tmp_path), [a, b])
    assert "sin IA" in how or "tapados" in how
    assert all(p.is_watertight for p in pieces)


def test_holopart_shims_match_brute_force():
    import torch

    from server.pipelines import part_complete as PC

    PC._install_shims()
    import torch_cluster

    x, y = torch.rand(500, 3), torch.rand(300, 3)
    np.testing.assert_array_equal(torch_cluster.nearest(x, y).numpy(), torch.cdist(x, y).argmin(1).numpy())
    pts = torch.rand(400, 3)
    batch = torch.arange(2).repeat_interleave(200)
    idx = torch_cluster.fps(pts, batch, ratio=0.25, random_start=False)
    assert len(idx) == 100 and len(set(idx.tolist())) == 100
    assert (idx[:50] < 200).all() and (idx[50:] >= 200).all()
