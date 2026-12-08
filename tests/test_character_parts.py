"""Personaje por partes: tapado de cortes, cámaras y nombres (los modelos de IA son opcionales)."""
import numpy as np
import pytest
import trimesh

from server.pipelines import character_parts as CP


def test_cap_holes_closes_cut():
    tube = trimesh.creation.cylinder(0.3, 1.0, sections=32)
    # Quitar las tapas: queda un tubo con dos bordes abiertos, como un brazo recién cortado.
    keep = np.nonzero(np.abs(tube.face_normals[:, 2]) < 0.5)[0]
    open_tube = tube.submesh([keep], append=True)
    assert not trimesh.Trimesh(open_tube.vertices, open_tube.faces, process=True).is_watertight
    capped, n = CP.cap_holes(open_tube)
    assert n == 2
    closed = trimesh.Trimesh(capped.vertices, capped.faces, process=True)
    assert closed.is_watertight and closed.volume > 0  # cerrado y con las caras hacia fuera


def test_frames_are_orthonormal_and_front_back_mirror():
    for az, el in CP.VIEWS:
        d, r, u = CP._frame(az, el)
        m = np.stack([d, r, u])
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-9)
    d0, r0, _ = CP._frame(0, 0)
    d1, r1, _ = CP._frame(180, 0)
    assert np.allclose(d0, -d1) and np.allclose(r0, -r1)


def test_render_zbuffer_hides_back():
    box = trimesh.creation.box((1, 1, 1))
    pts, face, col = CP._surface_samples(box, 250_000)  # densidad como en uso real
    img, px, py, vis, mask, zbuf = CP._render(pts, col, np.zeros(3), 0.9, 0, 0, 128)
    # Desde +Z se ve la cara de delante, nunca la de atrás.
    front = box.face_normals[face][:, 2] > 0.9
    back = box.face_normals[face][:, 2] < -0.9
    assert vis[front].mean() > 0.9 and vis[back].mean() < 0.05
    assert mask.mean() > 0.2 and np.isfinite(zbuf[mask]).all()


def test_remove_names_map_to_keys():
    pytest.importorskip("PySide6")
    from app.main import PART_KEYS, _plain

    assert PART_KEYS[_plain("Mano Izquierda")] == "mano_izq"
    assert PART_KEYS[_plain("sombrero")] == "casco"
    assert PART_KEYS[_plain(" Pie derecho ")] == "pie_der"
    assert set(PART_KEYS.values()) <= set(CP.ORDER)


@pytest.mark.skipif(not (CP.ready() and (CP.config.MODELS_DIR / CP.POSE_FILE).exists()),
                    reason="Sin los modelos de «Partes de personaje»")
def test_segment_simple_humanoid():
    pytest.importorskip("onnxruntime")
    # Un muñeco de cajas no parece una persona para los modelos: sólo se comprueba que todo el camino
    # corre (vistas, análisis, esqueleto o su ausencia) y que cada cara recibe una parte válida.
    parts = [trimesh.creation.box((0.36, 0.5, 0.2), trimesh.transformations.translation_matrix((0, 1.15, 0))),
             trimesh.creation.icosphere(2, 0.13).apply_translation((0, 1.55, 0))]
    for s in (-1, 1):
        parts.append(trimesh.creation.box((0.1, 0.55, 0.1), trimesh.transformations.translation_matrix((s * 0.27, 1.1, 0))))
        parts.append(trimesh.creation.box((0.14, 0.8, 0.14), trimesh.transformations.translation_matrix((s * 0.1, 0.45, 0))))
    doll = trimesh.util.concatenate(parts)
    doll.visual.face_colors = (200, 170, 140, 255)
    names, info = CP.segment(doll, CP.Parser(False), pose=CP.Pose(False), points=200_000)
    assert len(names) == len(doll.faces)
    assert set(names) <= set(CP.ORDER)
