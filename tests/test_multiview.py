"""Varias vistas: recorte con siluetas y reparto de archivos subidos por vista."""
import io
import json
import os
import time

import numpy as np
import pytest
from PIL import Image, ImageDraw

from server.pipelines import multiview as mv


def test_rot_y_left_is_objects_left():
    front = np.array([0.0, 0.0, -1.0])  # cámara mira hacia -Z: el objeto mira a +Z
    # Su izquierda es +X: la cámara de la vista izquierda está en +X y mira hacia -X.
    assert np.allclose(mv.rot_y(front, 1), [-1, 0, 0])
    assert np.allclose(mv.rot_y(front, 2), [0, 0, 1])


def test_carve_uses_side_silhouette():
    n = 40
    grid = mv.Grid(np.full(3, -1.0), np.full(3, 1.0), n, pad=1.0)
    p = grid.points().reshape(n, n, n, 3)
    occ = (np.abs(p) < 0.6).all(-1)  # TripoSR lo cree un cubo (demasiado profundo)
    front = mv.AXES[0]
    full = np.ones((60, 60), bool)
    thin = np.ones((60, 30), bool)  # de lado se ve la mitad de profundo
    rgb = np.zeros((60, 60, 3), np.float32)
    maps = {"front": mv.ViewMap(grid, occ, front, full, rgb),
            "left": mv.ViewMap(grid, occ, mv.rot_y(front, 1), thin, rgb[:, :30])}
    out = mv.carve(grid, occ, maps, grow=0.0)
    z = p[..., 2][out]
    x = p[..., 0][out]
    assert np.abs(z).max() < 0.42  # recortado a ~±0.3 (más el margen de la silueta)
    assert np.abs(x).max() > 0.55  # el ancho visto de frente no cambia


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["CRONO3D_DATA"] = str(tmp_path_factory.mktemp("data"))
    os.environ["CRONO3D_BACKEND"] = "mock"
    from fastapi.testclient import TestClient

    from server.main import app

    return TestClient(app)


def _png(color) -> bytes:
    img = Image.new("RGB", (128, 128), "white")
    ImageDraw.Draw(img).ellipse((30, 10, 98, 118), fill=color)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_view_order_maps_uploads(client):
    files = [("files", ("ref.png", _png((200, 0, 0)), "image/png")),
             ("files", ("ref.png", _png((0, 200, 0)), "image/png")),  # mismo nombre: no debe pisarse
             ("files", ("otra.png", _png((0, 0, 200)), "image/png"))]
    params = {"view_order": ["front", "back", "left"]}
    r = client.post("/jobs", data={"kind": "image_to_3d", "params": json.dumps(params)}, files=files)
    job_id = r.json()["id"]
    for _ in range(600):
        j = client.get(f"/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert j["status"] == "done", j.get("error")
    views = j["params"]["views"]
    assert set(views) == {"front", "back", "left"}
    assert len(set(views.values())) == 3
    assert j["params"]["input"] == views["front"]
    assert "frente" in j["message"]
