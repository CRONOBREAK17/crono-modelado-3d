"""Flujo VTuber: de un personaje generado a un avatar VRM con huesos, expresiones y física de pelo.

Este módulo corre en el servidor (numpy/trimesh/onnxruntime, CPU o GPU) y prepara una «guía»:
  1. Separa el personaje (character_parts) y encuentra su esqueleto (DWPose).
  2. Lo endereza: de frente hacia +Z, su izquierda en +X, pies en y=0 y la altura pedida en metros.
  3. Busca la cara en un primer plano (68 puntos de DWPose) y los lleva a 3D con el z-buffer.
  4. Escribe body.glb + hair.glb y guide.json (articulaciones y puntos de la cara).
Después blender_scripts/vtuber.py arma el rig, la pose T, la boca y las expresiones, y vrm.py
convierte el GLB de Blender en .vrm.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from . import character_parts as CP

# Índices de la cara en COCO-WholeBody (68 puntos al estilo dlib, desde el 23).
F0 = 23
JAW, BROW_R, BROW_L = range(0, 17), range(17, 22), range(22, 27)
NOSE_TIP = 30
EYE_R, EYE_L = range(36, 42), range(42, 48)  # derecho / izquierdo DEL PERSONAJE en dlib
MOUTH_OUT, MOUTH_IN = range(48, 60), range(60, 68)
HAIR_KEYS = {"pelo"}


def _rot_to_front(az: float) -> np.ndarray:
    """Matriz 3x3 que gira el modelo para que la vista az quede de frente (cámara en +Z)."""
    d, r, u = CP._frame(az, 0)
    return np.stack([r, u, -d])  # filas: nuevos ejes x, y, z


def _face_landmarks(mesh: trimesh.Trimesh, pose, head: np.ndarray, shw: float, size: int = 768):
    """68 puntos de la cara en 3D (marco ya enderezado) y su confianza, o None si no hay cara clara."""
    pts, _face, col = CP._surface_samples(mesh, 1_500_000, seed=1)
    radius = shw * 1.4
    img, _px, _py, _vis, mask, zbuf = CP._render(pts, col, head, radius, 0, 0, size)
    k, conf = pose(img, mask)
    k, conf = k[F0:F0 + 68], conf[F0:F0 + 68]
    if np.median(conf) < 0.3:
        return None
    s = radius / 0.92
    out = []
    for x, y in k:
        xi, yi = int(np.clip(round(x), 0, size - 1)), int(np.clip(round(y), 0, size - 1))
        win = zbuf[max(0, yi - 3):yi + 4, max(0, xi - 3):xi + 4]
        z = np.nanmin(np.where(np.isfinite(win), win, np.nan)) if np.isfinite(win).any() else 0.0
        X = (2 * x / (size - 1) - 1) * s
        Y = (1 - 2 * y / (size - 1)) * s
        # Cámara en +Z mirando a -Z: d = (0,0,-1), r = +X, u = +Y; la profundidad z va hacia -Z.
        out.append(head + np.array([X, Y, -z]))
    return np.array(out), conf


def _joints(kp_world, conf) -> dict:
    """Articulaciones del humanoide VRM a partir de los puntos del cuerpo."""
    P = lambda n: kp_world[CP.KP[n]]  # noqa: E731
    l_hip, r_hip, l_sh, r_sh = P("l_hip"), P("r_hip"), P("l_sh"), P("r_sh")
    hips = (l_hip + r_hip) / 2
    sh_mid = (l_sh + r_sh) / 2
    shw = float(np.linalg.norm(l_sh - r_sh))
    up = np.array([0.0, 1.0, 0.0])
    face = [CP.KP[n] for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear") if conf[CP.KP[n]] >= 0.3]
    head_c = kp_world[face].mean(0) if face else sh_mid + up * shw * 0.9
    torso = sh_mid - hips
    J = {
        "hips": hips + up * 0.02 * shw,
        "spine": hips + torso * 0.22,
        "chest": hips + torso * 0.50,
        "upperChest": hips + torso * 0.75,
        "neck": sh_mid + up * 0.08 * shw,
    }
    J["head"] = J["neck"] + (head_c - J["neck"]) * 0.45
    J["head"][2] = J["neck"][2] * 0.5 + head_c[2] * 0.5
    J["headTop"] = head_c + up * (head_c[1] - J["neck"][1]) * 1.1
    for s, S in (("l", "left"), ("r", "right")):
        sh, el, wr = P(f"{s}_sh"), P(f"{s}_el"), P(f"{s}_wr")
        hand = kp_world[list(CP.L_HAND if s == "l" else CP.R_HAND)]
        hc = conf[list(CP.L_HAND if s == "l" else CP.R_HAND)]
        tip = hand[hc >= 0.3].mean(0) if (hc >= 0.3).sum() >= 4 else wr + (wr - el) * 0.35
        J[f"{S}Shoulder"] = J["upperChest"] + (sh - J["upperChest"]) * 0.25 + up * 0.06 * shw
        J[f"{S}UpperArm"] = sh
        J[f"{S}LowerArm"] = el
        J[f"{S}Hand"] = wr
        J[f"{S}HandTip"] = wr + (tip - wr) * 1.4
        hip, kn, an = P(f"{s}_hip"), P(f"{s}_kn"), P(f"{s}_an")
        toes = [CP.KP[f"{s}_toe"], CP.KP[f"{s}_toe2"]]
        tp = kp_world[toes][conf[toes] >= 0.3]
        toe = tp.mean(0) if len(tp) else an + np.array([0, -an[1], 0.08 * shw * 2])
        J[f"{S}UpperLeg"] = hip
        J[f"{S}LowerLeg"] = kn
        J[f"{S}Foot"] = an
        J[f"{S}Toes"] = an + (toe - an) * 0.6
        J[f"{S}ToesTip"] = toe
    for k in [k for k in J if "Toes" in k]:
        J[k][1] = max(J[k][1], 0.0)
    return {k: [float(x) for x in v] for k, v in J.items()}


def _face_guide(F: np.ndarray, conf: np.ndarray) -> dict:
    """Puntos útiles de la cara (marco enderezado). El lado «left» es la izquierda del personaje (+X)."""
    g = lambda ids: F[list(ids)]  # noqa: E731
    eyes = {}
    for side, ids in (("right", EYE_R), ("left", EYE_L)):
        e = g(ids)
        # dlib: 0 y 3 son las comisuras, 1-2 párpado de arriba, 4-5 de abajo.
        eyes[side] = {"center": e.mean(0), "corner_a": e[0], "corner_b": e[3],
                      "upper": e[[1, 2]].mean(0), "lower": e[[4, 5]].mean(0)}
    # Si DWPose cambió los lados, se corrige con la x.
    if eyes["left"]["center"][0] < eyes["right"]["center"][0]:
        eyes["left"], eyes["right"] = eyes["right"], eyes["left"]
        brows = {"left": g(BROW_R), "right": g(BROW_L)}
    else:
        brows = {"left": g(BROW_L), "right": g(BROW_R)}
    mo, mi = g(MOUTH_OUT), g(MOUTH_IN)
    corners = sorted([mo[0], mo[6]], key=lambda p: p[0])  # [derecha (-x), izquierda (+x)]
    jaw = g(JAW)
    out = {
        "eyes": {s: {k: [float(x) for x in v] for k, v in e.items()} for s, e in eyes.items()},
        "brows": {s: [[float(x) for x in p] for p in b] for s, b in brows.items()},
        "mouth": {
            "corner_right": corners[0], "corner_left": corners[1],
            "upper": mo[3], "lower": mo[9], "inner_upper": mi[2], "inner_lower": mi[6],
            "center": (mi[2] + mi[6]) / 2,
        },
        "chin": jaw[8], "jaw_right": jaw[0], "jaw_left": jaw[16], "nose_tip": F[NOSE_TIP],
        "confidence": float(np.median(conf)),
    }
    for k in ("mouth",):
        out[k] = {n: [float(x) for x in v] for n, v in out[k].items()}
    for k in ("chin", "jaw_right", "jaw_left", "nose_tip"):
        out[k] = [float(x) for x in out[k]]
    return out


def _seg_dist(Q, pts):
    best = np.full(len(Q), np.inf)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = np.clip(((Q - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        best = np.minimum(best, np.linalg.norm(Q - (a + t[:, None] * ab), axis=1))
    return best


def refine_limbs(mesh: trimesh.Trimesh, names: np.ndarray, J: dict) -> np.ndarray:
    """Lo marcado como brazo o pierna que queda lejos del hueso (faldones de abrigo, capas pegadas
    al brazo en pose A) pasa al torso: al abrir los brazos en pose T se queda donde está."""
    names = names.copy()
    C = mesh.triangles_center
    for S, key in (("left", "izq"), ("right", "der")):
        for part, chain in ((f"brazo_{key}", [f"{S}UpperArm", f"{S}LowerArm", f"{S}Hand"]),
                            (f"pierna_{key}", [f"{S}UpperLeg", f"{S}LowerLeg", f"{S}Foot"])):
            idx = np.nonzero(names == part)[0]
            if len(idx) < 20:
                continue
            d = _seg_dist(C[idx], np.array([J[n] for n in chain]))
            r = np.median(d)
            far = d > 2.2 * r
            names[idx[far]] = "torso" if part.startswith("brazo") else "falda"
    return names


def prepare(mesh: trimesh.Trimesh, out_dir: Path, height: float = 1.6, use_gpu: bool = False,
            progress=lambda f, m: None) -> dict:
    """Analiza el personaje y deja body.glb, hair.glb (si hay pelo) y guide.json en out_dir."""
    parser = CP.Parser(use_gpu)
    pose = CP.Pose(use_gpu)  # sin esqueleto no hay avatar: aquí sí es obligatorio
    names, info = CP.segment(mesh, parser, pose=pose, progress=lambda f, m: progress(0.6 * f, m))
    if not info.get("skeleton"):
        raise RuntimeError("No encontré el esqueleto del personaje. Usa un personaje de cuerpo entero, "
                           "de frente y con los brazos un poco separados (pose A o T).")
    kp = info["_kp"]
    center, d, r, u = info["_frame"]
    kp_world = center + kp["p"][:, :1] * r + kp["p"][:, 1:2] * u + kp["p"][:, 2:3] * d

    # Enderezar: girar, centrar en la cadera, pies en el suelo y escalar a la altura pedida.
    progress(0.62, "Enderezando el personaje (de frente, pies en el suelo)")
    R = _rot_to_front(info["front_azimuth"])
    v = (mesh.vertices - center) @ R.T
    k = (kp_world - center) @ R.T
    hips = (k[CP.KP["l_hip"]] + k[CP.KP["r_hip"]]) / 2
    floor = v[:, 1].min()
    shift = np.array([hips[0], floor, hips[2]])
    scale = height / float(v[:, 1].max() - floor)
    T = np.eye(4)
    T[:3, :3] = R * scale
    T[:3, 3] = (-center @ R.T - shift) * scale
    norm = mesh.copy()
    norm.apply_transform(T)
    k = (k - shift) * scale

    joints = _joints(k, kp["c"])
    progress(0.68, "Buscando ojos, cejas y boca")
    head = np.array(joints["head"]) + (np.array(joints["headTop"]) - np.array(joints["head"])) * 0.35
    shw = float(np.linalg.norm(k[CP.KP["l_sh"]] - k[CP.KP["r_sh"]]))
    lm = _face_landmarks(norm, pose, head, shw)
    face = _face_guide(*lm) if lm is not None else None

    names = refine_limbs(norm, names, {k: np.array(v) for k, v in joints.items()})
    # Pelo aparte (para su física); lo demás es el cuerpo.
    hair = np.isin(names, list(HAIR_KEYS))
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, sel in (("body", ~hair), ("hair", hair)):
        if sel.sum() < 50:
            continue
        # Una pieza por parte del cuerpo (nombre del nodo = parte): Blender la usa para los pesos.
        scene = trimesh.Scene()
        for part_key in sorted(set(names[sel])):
            idx = np.nonzero(sel & (names == part_key))[0]
            if len(idx):
                piece = norm.submesh([idx], append=True)
                scene.add_geometry(piece, geom_name=part_key, node_name=part_key)
        p = out_dir / f"{key}.glb"
        scene.export(p)
        files[key] = p.name
    guide = {"height": height, "joints": joints, "face": face, "files": files,
             "front_azimuth": info["front_azimuth"], "device": info["device"],
             "hair_faces": int(hair.sum()), "faces": int(len(names))}
    (out_dir / "guide.json").write_text(json.dumps(guide, indent=1), encoding="utf-8")
    return guide
