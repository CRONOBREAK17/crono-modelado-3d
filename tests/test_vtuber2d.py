"""Estudio VTuber: capas 2D, relleno, seguimiento (filtro y conversión de gestos) y catálogo."""
import math
from pathlib import Path

import numpy as np
import pytest

from server import tracking as T
from server.pipelines import RUNNERS


def test_runners_registered():
    assert {"vtuber2d", "vtuber_character", "vtuber", "vtuber3d"} <= set(RUNNERS)


def test_requirements_say_what_is_missing(monkeypatch):
    import server.pipelines as P

    req = P.vtuber_requirements()
    for group in ("layers", "draw", "rig3d", "shape", "live"):
        assert req[group] and all({"ok", "name", "why", "required"} <= set(i) for i in req[group])
    with pytest.raises(RuntimeError, match="falta descargar en Requisitos: «A»"):
        P._missing([{"ok": False, "name": "A", "why": "x", "required": True},
                    {"ok": False, "name": "B", "why": "y", "required": False}], "probar")
    P._missing([{"ok": True, "name": "A", "why": "x", "required": True}], "probar")


def test_one_euro_smooths_and_converges():
    f = T.OneEuro()
    ys = [f(1.0 if i >= 10 else 0.0, i / 30) for i in range(60)]
    assert ys[9] == 0.0
    assert 0.0 < ys[10] < 1.0          # no salta de golpe
    assert ys[-1] == pytest.approx(1.0, abs=0.02)


def _rot_y(deg):
    a = math.radians(deg)
    return [[math.cos(a), 0, math.sin(a), 0], [0, 1, 0, 0], [-math.sin(a), 0, math.cos(a), 0], [0, 0, 0, 1]]


def test_blendshapes_to_params_mirror():
    p = T.blend_to_params({"eyeBlinkLeft": 0.9, "jawOpen": 0.5, "mouthSmileLeft": 0.6, "mouthSmileRight": 0.6,
                           "eyeLookOutLeft": 0.8, "eyeLookInRight": 0.8}, _rot_y(20), (0.7, 0.5))
    assert p["face"] and p["eyeL"] == 0 and p["eyeR"] == 1.0
    assert p["yaw"] < 0                 # gira a la izquierda de la pantalla (espejo)
    assert p["gazeX"] < 0               # mira a su izquierda = izquierda de la pantalla
    assert 0.5 < p["mouth"] <= 1 and p["smile"] > 0.5
    assert p["x"] < 0                   # a la derecha de la imagen = izquierda en espejo


def test_inpaint_fallback_fills_hole(monkeypatch):
    pytest.importorskip("cv2")
    from server.pipelines import inpaint as INP

    monkeypatch.setattr(INP, "ready", lambda: False)
    img = np.full((64, 64, 3), 200, np.uint8)
    mask = np.zeros((64, 64), bool)
    mask[20:40, 20:40] = True
    img[mask] = 0
    out = INP.inpaint(img, mask)
    assert out[mask].mean() > 150 and (out[~mask] == 200).all()


def test_build_layers_from_drawn_face(tmp_path):
    """Si están MediaPipe y su modelo: separa en capas una cara dibujada sencilla (o avisa claro)."""
    pytest.importorskip("mediapipe")
    from server.pipelines import vtuber_layers as V

    if not V.ready():
        pytest.skip("falta el modelo de puntos de la cara")
    sample = Path(__file__).parent / "data" / "vtuber_face.png"
    if not sample.exists():
        pytest.skip("sin imagen de prueba")
    rig = V.build(sample, tmp_path / "out")
    ids = {p["id"] for p in rig["parts"]}
    assert {"cuerpo", "cara", "ojo_l", "ojo_r", "iris_l", "iris_r"} <= ids
    assert "boca" in ids or {"labio_sup", "labio_inf"} <= ids
    assert (tmp_path / "out" / "rig.json").exists()
    for p in rig["parts"]:
        assert (tmp_path / "out" / p["file"]).exists()


def test_catalog_has_vtuber_models():
    pytest.importorskip("PySide6")
    from app import components as comps

    face = comps.by_id("vt_face")
    assert face.dest == "vtuber/face_landmarker.task" and face.kind == "url"
    assert comps.by_id("lama").dest == "inpaint/lama_fp32.onnx"
    assert comps.by_id("isnet_anime").dest == "rembg/isnet-anime.onnx"
    an = comps.by_id("animagine")
    assert an.kind == "hf" and "unet/*" in an.include and not any("animagine-xl-4.0" in p for p in an.include)
    # Los caminos del catálogo y los del servidor deben coincidir.
    from server.pipelines import inpaint as INP
    from server.pipelines import vtuber_layers as V

    assert str(V.LANDMARKER_FILE).replace("\\", "/") == face.dest
    assert str(INP.MODEL_FILE).replace("\\", "/") == comps.by_id("lama").dest
    assert str(T.LANDMARKER).replace("\\", "/") == face.dest


def test_gpu_only_models_explain_on_cpu(tmp_path, monkeypatch):
    import server.pipelines as P

    monkeypatch.setattr(P, "use_gpu", lambda engine: False)
    monkeypatch.setattr(P, "vtuber_requirements", lambda: {
        "gpu": False, "rig3d": [], "shape": [], "draw": [], "layers": [], "live": []})

    class Ctx:
        dir = tmp_path

        def progress(self, *a):
            pass

    with pytest.raises(RuntimeError, match="Animagine XL 4.0 necesita una GPU NVIDIA"):
        P.vtuber_character(Ctx(), {"prompt": "chica", "model": "animagine"})
    with pytest.raises(RuntimeError, match="Hunyuan3D 2.1 necesita una GPU NVIDIA"):
        P.vtuber3d(Ctx(), {"prompt": "chica", "shape": "hunyuan21"})


def test_layers_save_color_zones(tmp_path):
    """Las capas de cuerpo, cara y pelo traen su mapa de zonas para la paleta."""
    from server.pipelines import vtuber_layers as V

    if not V.ready():
        pytest.skip("Falta MediaPipe o face_landmarker.task")
    from pathlib import Path

    rig = V.build(Path(__file__).parent / "data" / "vtuber_face.png", tmp_path)
    mats = {p["id"]: p.get("mat") for p in rig["parts"]}
    assert mats.get("cuerpo") and mats.get("cara")
    assert all((tmp_path / m).exists() for m in mats.values() if m)
    assert {"skin", "hair", "cloth", "eyes", "brows"} <= set(rig["colors"])


def test_psd_export_uses_standard_names(tmp_path):
    from pathlib import Path

    pytest.importorskip("psd_tools")
    from server.pipelines import vtuber_layers as V
    from server.pipelines.vtuber_psd import export_psd

    if not V.ready():
        pytest.skip("Falta MediaPipe o face_landmarker.task")
    V.build(Path(__file__).parent / "data" / "vtuber_face.png", tmp_path)
    from psd_tools import PSDImage

    psd = PSDImage.open(export_psd(tmp_path / "rig.json", tmp_path / "x.psd"))
    names = [l.name for l in psd]
    assert names[0] == "body" and "face" in names and "front hair" in names
    assert any(n.startswith("eyewhite-") for n in names)
