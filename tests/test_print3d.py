"""Impresión 3D (revisión + STL/3MF) y «Aplicar transformación» del visor."""
import zipfile

import numpy as np
import trimesh

from server.pipelines import print_check as P


def test_box_is_printable(tmp_path):
    box = trimesh.creation.box((0.2, 0.5, 0.1))  # metros, Y arriba
    m = P.to_print_space(box, 100)
    np.testing.assert_allclose(m.extents, [40, 20, 100], atol=1e-6)  # Z arriba, 100 mm de alto
    assert abs(m.bounds[0][2]) < 1e-9  # apoyado en la cama
    r = P.analyze(m, 0.8)
    assert r["printable"] and r["watertight"] and r["bodies"] == 1
    assert abs(r["volume_cm3"] - 80.0) < 0.01
    p = P.export_3mf(m, tmp_path / "caja.3mf", "caja")
    with zipfile.ZipFile(p) as z:
        assert {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"} <= set(z.namelist())
        assert 'unit="millimeter"' in z.read("3D/3dmodel.model").decode()


def test_holes_and_repair():
    box = trimesh.creation.box((1, 1, 1))
    box.update_faces(np.arange(len(box.faces)) != 0)  # quita un triángulo: queda un hueco
    m = P.to_print_space(box, 50)
    r = P.analyze(m, 0.8)
    assert not r["watertight"] and r["holes"] > 0 and r["issues"]
    fixed = P.repair(m)
    assert P.analyze(fixed, 0.8)["watertight"]


def test_thin_wall_detected():
    plate = trimesh.creation.box((1.0, 1.0, 0.002))  # 1 m x 1 m x 2 mm
    m = P.to_print_space(plate, 1000)  # 1000 mm de alto -> la placa mide 2 mm de grosor
    assert P.analyze(m, 0.8)["thin_fraction"] < 0.02
    assert P.analyze(m, 5.0)["thin_fraction"] > 0.5


def test_transform_job(tmp_path):
    from server import pipelines
    from server import vrm

    src = tmp_path / "in.glb"
    trimesh.creation.box((1, 1, 1)).export(str(src))

    class J:
        params = {}

    class Ctx:
        dir = tmp_path
        job = J()
        outputs = {}

        def progress(self, *_):
            pass

        def add_output(self, n, p):
            self.outputs[n] = p

    ctx = Ctx()
    mat = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1]
    pipelines.transform_model(ctx, {"input": "in.glb", "matrix": mat})
    gltf, _ = vrm.read_glb(ctx.outputs["mesh"])
    root = gltf["nodes"][gltf["scenes"][0]["nodes"][0]]
    assert root["name"] == "CRONO_Transform" and root["matrix"][12] == 2
    from server.meshio_utils import load_mesh

    np.testing.assert_allclose(load_mesh(ctx.outputs["mesh"]).bounds[0][0], 1.5, atol=1e-6)
