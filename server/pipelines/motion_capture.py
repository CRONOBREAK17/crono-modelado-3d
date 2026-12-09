"""Animación desde video: tu movimiento grabado con el celular o la webcam pasa al personaje.

1. MediaPipe Pose (Google, Apache-2.0) saca 33 puntos del cuerpo en 3D (metros) de cada cuadro.
   Corre en la CPU y es rápido (unos 20-40 cuadros por segundo); con o sin GPU funciona igual.
2. Se suavizan y se pasan al espacio de la armadura de CRONO: Z arriba, el personaje mira a -Y y
   su izquierda es +X (ver blender_scripts/anim_lib.py).
3. Blender (blender_scripts/mocap.py) gira cada hueso del esqueleto humanoide para seguir esos
   puntos y guarda el clip junto a las animaciones que ya tenía.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import config

MODEL_REL = "mocap/pose_landmarker_heavy.task"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".wmv"}

# Índices de MediaPipe Pose -> nombre (lado = lado de la persona).
LM = {"nose": 0, "ear_l": 7, "ear_r": 8, "shoulder_l": 11, "shoulder_r": 12, "elbow_l": 13, "elbow_r": 14,
      "wrist_l": 15, "wrist_r": 16, "index_l": 19, "index_r": 20, "hip_l": 23, "hip_r": 24,
      "knee_l": 25, "knee_r": 26, "ankle_l": 27, "ankle_r": 28, "toe_l": 31, "toe_r": 32}


def model_path() -> Path:
    return config.MODELS_DIR / MODEL_REL


def ready() -> bool:
    try:
        import mediapipe  # noqa: F401
    except ImportError:
        return False
    return model_path().is_file()


def to_armature(p: np.ndarray) -> np.ndarray:
    """MediaPipe (x a la derecha de la imagen, y abajo, z hacia el fondo) -> armadura (Z arriba,
    mira a -Y). La persona mira a la cámara: su izquierda es +x de la imagen y su frente es -z."""
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def mirror(joints: dict) -> dict:
    """Video de webcam en espejo: la izquierda y la derecha están cambiadas."""
    out = {}
    for k, v in joints.items():
        k2 = k[:-1] + ("r" if k.endswith("_l") else "l") if k[-2:] in ("_l", "_r") else k
        out[k2] = v * np.array([-1.0, 1.0, 1.0])
    return out


def smooth(frames: list, alpha: float = 0.45) -> list:
    """Media exponencial hacia delante y hacia atrás (sin retraso); rellena cuadros sin persona."""
    keys = list(LM)
    T = len(frames)
    arr = np.full((T, len(keys), 3), np.nan)
    for t, f in enumerate(frames):
        if f is not None:
            arr[t] = [f[k] for k in keys]
    valid = ~np.isnan(arr[:, 0, 0])
    if not valid.any():
        raise RuntimeError("No encontré a ninguna persona en el video. Graba el cuerpo entero, de frente y "
                           "con buena luz.")
    idx = np.where(valid)[0]
    for t in range(T):  # rellena con el cuadro válido más cercano
        if not valid[t]:
            arr[t] = arr[idx[np.abs(idx - t).argmin()]]

    def ema(a):
        out = a.copy()
        for t in range(1, len(a)):
            out[t] = alpha * a[t] + (1 - alpha) * out[t - 1]
        return out

    arr = (ema(arr) + ema(arr[::-1])[::-1]) / 2
    return [{k: arr[t, i] for i, k in enumerate(keys)} for t in range(T)]


def torso_left(f: dict) -> np.ndarray:
    """Dirección «izquierda» del torso: promedio de la línea de hombros y la de caderas (la profundidad
    que estima MediaPipe es ruidosa, juntar las dos la estabiliza)."""
    v = (f["shoulder_l"] - f["shoulder_r"]) + (f["hip_l"] - f["hip_r"])
    return v / (np.linalg.norm(v) or 1.0)


def face_camera(frames: list, calib: int = 10) -> list:
    """Al empezar la persona mira a la cámara: se quita el giro que MediaPipe le pone de más al
    principio (mediana de los primeros cuadros), así el personaje arranca mirando al frente."""
    yaws = [np.arctan2(torso_left(f)[1], torso_left(f)[0]) for f in frames[:calib]]
    y0 = float(np.median(yaws))
    c, s = np.cos(-y0), np.sin(-y0)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return [{k: rot @ v for k, v in f.items()} for f in frames]


def extract(video: Path, max_seconds: float = 30.0, fps_out: float = 30.0, use_mirror: bool = False,
            move_root: bool = True, progress=None) -> dict:
    """Lee el video y devuelve los puntos de cada cuadro (en metros, espacio de la armadura)."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("No pude abrir el video (prueba con MP4).")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(src_fps / fps_out))
    limit = int(max_seconds * src_fps) if max_seconds > 0 else 10**9
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path())),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1,
                                        min_pose_detection_confidence=0.4, min_tracking_confidence=0.4)
    frames, hips, heights, times = [], [], [], []
    with vision.PoseLandmarker.create_from_options(opts) as det:
        i = 0
        while i < limit:
            ok, bgr = cap.read()
            if not ok:
                break
            if i % step == 0:
                h, w = bgr.shape[:2]
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                res = det.detect_for_video(img, int(i * 1000 / src_fps))
                if res.pose_world_landmarks:
                    wl = np.array([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]])
                    il = np.array([[p.x * w, p.y * h] for p in res.pose_landmarks[0]])
                    j = {k: to_armature(wl[n]) for k, n in LM.items()}
                    frames.append(mirror(j) if use_mirror else j)
                    hips.append((il[23] + il[24]) / 2)
                    heights.append(np.linalg.norm((il[11] + il[12]) / 2 - (il[27] + il[28]) / 2) or 1.0)
                else:
                    frames.append(None)
                    hips.append(None)
                    heights.append(None)
                times.append(i / src_fps)
                if progress and len(frames) % 15 == 0:
                    done = i / min(limit, total) if total else 0
                    progress(min(done, 1.0), f"Leyendo el movimiento: {len(frames)} cuadros")
            i += 1
    cap.release()
    if not frames:
        raise RuntimeError("El video no tiene cuadros.")
    frames = face_camera(smooth(frames))
    # Desplazamiento del cuerpo en la imagen (fracción de la altura de la persona): saltos, pasos.
    roots = [[0.0, 0.0, 0.0] for _ in frames]
    good = [k for k, hp in enumerate(hips) if hp is not None]
    if move_root and good:
        h0 = hips[good[0]]
        bh = float(np.median([heights[k] for k in good])) * 1.15  # hombro-tobillo ≈ 87 % de la altura
        last = h0
        for k in range(len(frames)):
            hp = hips[k] if hips[k] is not None else last
            last = hp
            dx, dy = (hp - h0) / bh
            roots[k] = [float(-dx if use_mirror else dx), 0.0, float(-dy)]
        r = np.array(roots)
        for _ in range(2):  # suavizado ligero
            r[1:-1] = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4
        roots = r.tolist()
    return {"fps": float(fps_out if step > 1 else src_fps), "times": [t - times[0] for t in times],
            "frames": [{k: [float(x) for x in v] for k, v in f.items()} for f in frames], "root": roots,
            "found": len(good), "total": len(frames)}


def save(data: dict, path: Path) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path
