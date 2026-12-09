"""Animación desde video (lectura y limpieza de poses) y textura con texto (cámara y proyección)."""
import numpy as np
import pytest
import trimesh

from server.pipelines import motion_capture as MC
from server.pipelines import text_texture as TT


def _pose(left_dir=(1.0, 0.0, 0.0)):
    d = np.array(left_dir, float)
    f = {k: np.zeros(3) for k in MC.LM}
    f["shoulder_l"], f["shoulder_r"] = d * 0.2 + [0, 0, 1.4], -d * 0.2 + [0, 0, 1.4]
    f["hip_l"], f["hip_r"] = d * 0.1 + [0, 0, 0.9], -d * 0.1 + [0, 0, 0.9]
    return f


def test_to_armature_axes():
    # MediaPipe: y hacia abajo, z hacia el fondo -> armadura: Z arriba, Y hacia el fondo.
    p = MC.to_armature(np.array([0.3, -1.0, 0.5]))
    assert np.allclose(p, [0.3, 0.5, 1.0])


def test_mirror_swaps_sides_and_flips_x():
    f = _pose()
    m = MC.mirror(f)
    assert np.allclose(m["shoulder_r"], f["shoulder_l"] * [-1, 1, 1])
    assert np.allclose(m["shoulder_l"], f["shoulder_r"] * [-1, 1, 1])


def test_smooth_fills_missing_frames():
    frames = [_pose(), None, _pose()]
    out = MC.smooth(frames)
    assert len(out) == 3 and np.allclose(out[1]["shoulder_l"], frames[0]["shoulder_l"])


def test_smooth_without_person_errors():
    with pytest.raises(RuntimeError, match="ninguna persona"):
        MC.smooth([None, None])


def test_face_camera_removes_initial_turn():
    a = np.radians(30)
    frames = [_pose((np.cos(a), np.sin(a), 0.0)) for _ in range(5)]
    out = MC.face_camera(frames)
    left = MC.torso_left(out[0])
    assert np.allclose(left, [1, 0, 0], atol=1e-6)


def test_mocap_job_needs_component(monkeypatch, tmp_path):
    from server import pipelines as P

    monkeypatch.setattr(MC, "ready", lambda: False)
    with pytest.raises(RuntimeError, match="Requisitos"):
        P.RUNNERS["mocap"](None, {})


def test_render_and_project_share_the_camera(tmp_path):
    box = trimesh.creation.box((1.0, 2.0, 0.5))
    img = TT.render_view(box, 180, 64, 20_000)
    arr = np.asarray(img)
    assert arr.shape == (64, 64, 3) and (arr.min(2) < 245).any()
    img.save(tmp_path / "ref.png")
    tex = TT.project(box, tmp_path / "ref.png", 180)
    uv = tex.visual.uv
    assert uv.min() >= 0 and uv.max() <= 1
    # Visto desde -Z la izquierda de la imagen es +X: los vértices con más X quedan con u menor.
    assert uv[box.vertices[:, 0].argmax(), 0] < uv[box.vertices[:, 0].argmin(), 0]


def test_front_without_photo_is_app_default():
    box = trimesh.creation.box((1, 1, 1))
    assert TT.front_azimuth(box, None) == 180.0
    assert TT.front_azimuth(box, None, "front_pz") == 0.0


def test_text_texture_cpu_needs_turbo(monkeypatch, tmp_path):
    from server import pipelines as P
    from server.pipelines import cpu_models as cm

    trimesh.creation.box((1, 1, 1)).export(str(tmp_path / "in.glb"))

    class Ctx:
        dir = tmp_path

        def progress(self, *_):
            pass

    monkeypatch.setattr(P, "use_gpu", lambda *_: False)
    monkeypatch.setattr(cm, "turbo_ready", lambda: False)
    monkeypatch.setattr(P, "resolve_input", lambda ctx, params, **k: tmp_path / "in.glb")
    with pytest.raises(RuntimeError, match="SD-Turbo"):
        P.RUNNERS["texture"](Ctx(), {"input": "in.glb", "prompt": "oro"})
