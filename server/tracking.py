"""Seguimiento en vivo para VTuber: cámara (cara) y micrófono (voz), todo local.

Corre en el proceso del servidor, en un hilo: la cámara se lee con OpenCV, MediaPipe Face Landmarker
(con «blendshapes» y la matriz de la cabeza) da giro, ojos, mirada, boca, sonrisa y cejas, y un filtro
One-Euro quita el temblor sin meter retraso. El micrófono (sounddevice) da el volumen para mover la boca
cuando no hay cámara o la boca no se ve.

Los visores (VTuber 2D y el avatar 3D) se conectan a ws://<servidor>/vtuber/ws y reciben ~30 veces por
segundo un JSON con valores ya normalizados. Convención «espejo»: si giras a tu izquierda, el avatar gira
hacia la izquierda de la pantalla, como en un espejo.
"""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path

from . import config

LANDMARKER = Path("vtuber") / "face_landmarker.task"


class OneEuro:
    """Filtro One-Euro (Casiez et al. 2012): suave cuando estás quieto, rápido cuando te mueves."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        r = 2 * math.pi * cutoff * dt
        return r / (r + 1)

    def __call__(self, x: float, t: float) -> float:
        if self.t is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = max(1e-3, t - self.t)
        self.t = t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


def _clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def blend_to_params(bs: dict, matrix=None, center=(0.5, 0.5)) -> dict:
    """Blendshapes de MediaPipe (+ matriz 4×4 de la cabeza) -> parámetros del avatar (espejo)."""
    g = lambda k: float(bs.get(k, 0.0))  # noqa: E731
    out = {"face": True}
    if matrix is not None:
        m = matrix
        yaw = math.atan2(m[0][2], m[2][2])
        pitch = math.asin(_clamp(-m[1][2], -1, 1))
        roll = math.atan2(m[1][0], m[0][0])
        out["yaw"] = _clamp(-yaw / math.radians(35), -1, 1)
        out["pitch"] = _clamp(pitch / math.radians(25), -1, 1)
        out["roll"] = _clamp(-roll, -0.6, 0.6)
    else:
        out.update(yaw=0.0, pitch=0.0, roll=0.0)
    # Ojos: 1 abierto, 0 cerrado, >1 muy abiertos. «Left» es el ojo izquierdo de la persona, que en espejo
    # queda a la izquierda de la pantalla (el ojo «l» del modelo).
    for side, key in (("eyeL", "Left"), ("eyeR", "Right")):
        blink = g(f"eyeBlink{key}")
        out[side] = _clamp(1.0 - _clamp((blink - 0.15) / 0.55) + 0.25 * g(f"eyeWide{key}"), 0, 1.15)
    look_left = (g("eyeLookOutLeft") + g("eyeLookInRight")) / 2   # la persona mira a su izquierda
    look_right = (g("eyeLookInLeft") + g("eyeLookOutRight")) / 2
    out["gazeX"] = _clamp((look_right - look_left) * 1.6, -1, 1)
    out["gazeY"] = _clamp(((g("eyeLookDownLeft") + g("eyeLookDownRight")) -
                           (g("eyeLookUpLeft") + g("eyeLookUpRight"))) * 0.9, -1, 1)
    out["mouth"] = _clamp((g("jawOpen") - 0.04) * 1.6)
    out["smile"] = _clamp((g("mouthSmileLeft") + g("mouthSmileRight")) / 2 * 1.4
                          - (g("mouthFrownLeft") + g("mouthFrownRight")) / 2, -1, 1)
    out["brow"] = _clamp(g("browInnerUp") * 1.2 + (g("browOuterUpLeft") + g("browOuterUpRight")) * 0.4
                         - (g("browDownLeft") + g("browDownRight")) * 0.6, -1, 1)
    out["x"] = _clamp(-(center[0] - 0.5) * 2, -1, 1)
    return out


class Tracker:
    """Un solo seguidor por servidor (una cámara y un micrófono)."""

    KEYS = ("yaw", "pitch", "roll", "eyeL", "eyeR", "gazeX", "gazeY", "mouth", "smile", "brow", "x")

    def __init__(self):
        self.lock = threading.Lock()
        self.state: dict = {"face": False, "voice": 0.0}
        self.status: dict = {"running": False, "camera": None, "mic": None, "fps": 0.0, "error": ""}
        self.seq = 0
        self._stop = threading.Event()
        self._thread = None
        self._mic = None
        self._voice = 0.0
        self.filters = {k: OneEuro() for k in self.KEYS}
        self.filters["eyeL"] = OneEuro(3.0, 0.3)
        self.filters["eyeR"] = OneEuro(3.0, 0.3)
        self.filters["mouth"] = OneEuro(3.0, 0.3)
        # Postura neutra (giro con el que te sientas normalmente): se toma sola al empezar y con «Centrar».
        self.neutral = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "x": 0.0}
        self._calib: list | None = None

    # ---------------------------------------------------------------- micrófono
    def _start_mic(self, device):
        import numpy as np
        import sounddevice as sd  # type: ignore

        def cb(indata, frames, t, status):  # noqa: ARG001
            rms = float(np.sqrt(np.mean(np.square(indata[:, 0]))) + 1e-9)
            db = 20 * math.log10(rms)
            level = _clamp((db + 52) / 32)
            # sube rápido y baja un poco más lento: la boca no «parpadea»
            self._voice = level if level > self._voice else self._voice * 0.72 + level * 0.28

        dev = None if device in (None, "", "default") else device
        self._mic = sd.InputStream(device=dev, channels=1, samplerate=16000, blocksize=512, callback=cb)
        self._mic.start()
        self.status["mic"] = sd.query_devices(dev, kind="input")["name"] if dev is not None else \
            sd.query_devices(kind="input")["name"]

    # ---------------------------------------------------------------- cámara
    def _loop(self, camera: int, width: int, fps_cap: int):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        cap = None
        det = None
        try:
            if camera is not None and camera >= 0:
                cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(camera)
                if not cap.isOpened():
                    raise RuntimeError(f"No pude abrir la cámara {camera}. ¿La usa otro programa?")
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(width * 9 / 16))
                cap.set(cv2.CAP_PROP_FPS, fps_cap)
                path = config.MODELS_DIR / LANDMARKER
                if not path.exists():
                    raise RuntimeError("Falta «Puntos de la cara (MediaPipe)»: descárgalo en Requisitos.")
                opts = vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(path)), running_mode=vision.RunningMode.VIDEO,
                    num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True,
                    min_face_detection_confidence=0.4, min_tracking_confidence=0.4)
                det = vision.FaceLandmarker.create_from_options(opts)
                self.status["camera"] = camera
            t0, n, last_ts = time.time(), 0, -1
            frame_dt = 1.0 / max(5, fps_cap)
            while not self._stop.is_set():
                tick = time.time()
                out = {"face": False}
                if cap is not None:
                    ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.05)
                        continue
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    ts = int(tick * 1000)
                    ts = max(ts, last_ts + 1)
                    last_ts = ts
                    r = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                    if r.face_landmarks:
                        bs = {c.category_name: c.score for c in r.face_blendshapes[0]} if r.face_blendshapes else {}
                        mat = r.facial_transformation_matrixes[0].tolist() if r.facial_transformation_matrixes else None
                        lm = r.face_landmarks[0]
                        cx = sum(p.x for p in lm) / len(lm)
                        cy = sum(p.y for p in lm) / len(lm)
                        raw = blend_to_params(bs, mat, (cx, cy))
                        if self._calib is not None:
                            self._calib.append({k: raw[k] for k in self.neutral})
                            if len(self._calib) >= 12:
                                self.neutral = {k: sum(c[k] for c in self._calib) / len(self._calib)
                                                for k in self.neutral}
                                self._calib = None
                        for k, v in self.neutral.items():
                            raw[k] = raw[k] - v
                        out = {"face": True}
                        for k in self.KEYS:
                            out[k] = round(self.filters[k](raw[k], tick), 4)
                n += 1
                if tick - t0 >= 1.0:
                    self.status["fps"] = round(n / (tick - t0), 1)
                    t0, n = tick, 0
                out["voice"] = round(self._voice, 3)
                out["t"] = round(tick, 3)
                with self.lock:
                    self.state = out
                    self.seq += 1
                if cap is None:
                    time.sleep(1 / 30)
                else:
                    time.sleep(max(0.0, frame_dt - (time.time() - tick)))
        except Exception as exc:  # noqa: BLE001
            self.status["error"] = str(exc)
        finally:
            if cap is not None:
                cap.release()
            if det is not None:
                try:
                    det.close()
                except Exception:  # noqa: BLE001
                    pass
            self.status["running"] = False

    # ---------------------------------------------------------------- control
    def start(self, camera: int | None = 0, mic: bool = True, mic_device=None, width: int = 640, fps: int = 30):
        self.stop()
        self.status = {"running": True, "camera": None, "mic": None, "fps": 0.0, "error": ""}
        self._stop.clear()
        self._calib = []
        if mic:
            try:
                self._start_mic(mic_device)
            except Exception as exc:  # noqa: BLE001
                self.status["error"] = f"Micrófono: {exc}"
        self._thread = threading.Thread(target=self._loop, args=(camera, width, fps), daemon=True, name="vtuber-track")
        self._thread.start()
        return self.status

    def calibrate(self):
        """Toma tu postura actual como «mirando de frente» (promedio de los próximos 12 cuadros)."""
        self._calib = []
        return self.status

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self._thread = None
        if self._mic is not None:
            try:
                self._mic.stop()
                self._mic.close()
            except Exception:  # noqa: BLE001
                pass
        self._mic = None
        self._voice = 0.0
        self.status["running"] = False
        with self.lock:
            self.state = {"face": False, "voice": 0.0}
            self.seq += 1
        return self.status

    def snapshot(self) -> tuple[int, dict]:
        with self.lock:
            return self.seq, dict(self.state)


def list_cameras(max_index: int = 5) -> list[dict]:
    """Cámaras que se pueden abrir (índice para OpenCV). Se salta la que ya esté en uso por el seguidor."""
    import cv2

    found = []
    for i in range(max_index):
        if TRACKER.status.get("running") and TRACKER.status.get("camera") == i:
            found.append({"index": i, "name": f"Cámara {i + 1} (en uso)"})
            continue
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            found.append({"index": i, "name": f"Cámara {i + 1}"})
        cap.release()
    return found


def list_mics() -> list[dict]:
    try:
        import sounddevice as sd  # type: ignore
    except ImportError:
        return []
    out, seen = [], set()
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and d["name"] not in seen and d["hostapi"] == 0:
            seen.add(d["name"])
            out.append({"index": i, "name": d["name"]})
    return out


TRACKER = Tracker()
