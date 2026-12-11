"""Catálogo de componentes descargables y chequeo de requisitos del sistema.

Los tamaños de los modelos se piden en vivo a la API de Hugging Face; si no
hay internet se usa la estimación guardada aquí.
"""
from __future__ import annotations

import ctypes
import fnmatch
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .paths import GPU_MARKER, MODELS_DIR, ROOT, TOOLS_DIR, VENV_PY

GB = 1024**3
HF = "https://huggingface.co"


@dataclass
class Component:
    id: str
    name: str
    description: str
    kind: str  # "hf" | "url" | "blender" | "env"
    estimate_bytes: int
    needed_for: str
    recommended: bool = True
    repo: str = ""
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    url: str = ""
    dest: str = ""  # relativo a MODELS_DIR (url)
    gated: bool = False
    script: str = "setup_gpu.ps1"  # env: instalador que se ejecuta
    script_args: list[str] = field(default_factory=list)  # env: argumentos para el script
    wait_for: list[str] = field(default_factory=list)  # env: ids de descargas que deben terminar antes
    marker: str = ""  # env: archivo (relativo a ROOT) que indica que quedó instalado
    # Rellenado en tiempo de ejecución
    files: list[dict] = field(default_factory=list)  # [{"path", "size", "url", "dest"}]
    size_bytes: int | None = None
    size_error: str = ""

    @property
    def size(self) -> int:
        return self.size_bytes if self.size_bytes is not None else self.estimate_bytes

    def hf_dir(self) -> Path:
        return MODELS_DIR / self.repo

    def location(self) -> Path:
        """Dónde está (o dónde se va a descargar) el componente."""
        if self.kind == "hf":
            return self.hf_dir()
        if self.kind == "url":
            return MODELS_DIR / self.dest
        if self.kind == "blender":
            found = find_portable_blender() or system_blender()
            return Path(found).parent if found else TOOLS_DIR
        if self.marker:  # entornos de IA: carpeta .venv_* dentro de la app
            return ROOT / Path(self.marker).parent
        return ROOT / ".venv"

    @property
    def in_models_dir(self) -> bool:
        """¿Se guarda en la carpeta de modelos (la que se puede cambiar)?"""
        return self.kind in ("hf", "url")

    def installed(self) -> bool:
        if self.kind == "hf":
            marker = self.hf_dir() / f".crono3d_{self.id}.json"
            if not path_ok(marker):
                return False
            try:  # el marcador lista los archivos: si falta alguno (quedó en .part), no está instalado
                files = json.loads(marker.read_text(encoding="utf-8")).get("files") or []
            except (OSError, ValueError):
                return True
            return all(path_ok(self.hf_dir() / f) for f in files)
        if self.kind == "url":
            return path_ok(MODELS_DIR / self.dest)
        if self.kind == "blender":
            return find_portable_blender() is not None or system_blender() is not None
        if self.kind == "env":
            if self.marker:
                return (ROOT / self.marker).exists()
            return GPU_MARKER.exists() and VENV_PY.exists()
        return False


CATALOG: list[Component] = [
    Component(
        id="env", kind="env", name="Motor de IA (Python 3.10 + PyTorch CUDA)",
        description="Entorno con PyTorch 2.5.1 para CUDA 12.4, repos de Hunyuan3D y Stable Fast 3D "
                    "y sus extensiones compiladas. Necesita CUDA Toolkit y VS Build Tools.",
        estimate_bytes=int(7 * GB), needed_for="Todo lo que usa la GPU",
    ),
    Component(
        id="hy21", kind="hf", name="Hunyuan3D 2.1 — forma (calidad)",
        description="Imagen a malla 3D de alta calidad. ~10 GB de VRAM.",
        repo="tencent/Hunyuan3D-2.1", include=["hunyuan3d-dit-v2-1/*"],
        estimate_bytes=int(7.37e9), needed_for="Imagen→3D, Texto→3D",
    ),
    Component(
        id="hy2paint", kind="hf", name="Hunyuan3D 2 — texturas PBR",
        description="Pinta la malla con texturas a partir de la imagen (con descarga a RAM).",
        repo="tencent/Hunyuan3D-2",
        include=["hunyuan3d-paint-v2-0-turbo/*", "hunyuan3d-delight-v2-0/*"],
        exclude=["hunyuan3d-paint-v2-0-turbo/unet/diffusion_pytorch_model.safetensors", "*.md", "*.gitattributes"],
        estimate_bytes=int(14.6e9), needed_for="Textura",
    ),
    Component(
        id="hy2mini", kind="hf", name="Hunyuan3D 2 mini — forma rápida",
        description="Versión ligera (~6 GB de VRAM), más rápida y algo menos detallada.",
        repo="tencent/Hunyuan3D-2mini", include=["hunyuan3d-dit-v2-mini/*"],
        exclude=["*.ckpt"], estimate_bytes=int(3.82e9), needed_for="Imagen→3D rápido",
        recommended=False,
    ),
    Component(
        id="hy2mv", kind="hf", name="Hunyuan3D 2mv — varias vistas",
        description="Forma a partir de 2 a 4 fotos del objeto (frente, izquierda, atrás, derecha). "
                    "Más fiel por detrás y de lado. ~6-8 GB de VRAM.",
        repo="tencent/Hunyuan3D-2mv", include=["hunyuan3d-dit-v2-mv/*"],
        exclude=["*.ckpt"], estimate_bytes=int(4.93e9), needed_for="Imagen→3D con varias vistas",
        recommended=False,
    ),
    Component(
        id="sdxl", kind="hf", name="SDXL-Turbo — texto a imagen",
        description="Genera la imagen de referencia para Texto→3D (fp16).",
        repo="stabilityai/sdxl-turbo",
        include=["*.json", "*.txt", "*fp16.safetensors"], exclude=["sd_xl_turbo_1.0_fp16.safetensors"],
        estimate_bytes=int(6.94e9), needed_for="Texto→3D",
    ),
    Component(
        id="sf3d", kind="hf", name="Stable Fast 3D — vista previa",
        description="Modelo texturizado en segundos (~6 GB de VRAM). Requiere aceptar la licencia "
                    "en Hugging Face y poner tu token.",
        repo="stabilityai/stable-fast-3d", include=["config.yaml", "model.safetensors"],
        estimate_bytes=int(4.02e9), needed_for="Imagen→3D rápido", gated=True, recommended=False,
    ),
    Component(
        id="rembg", kind="url", name="Quitar fondo (U²-Net)",
        description="Separa el objeto del fondo antes de generar.",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
        dest="rembg/u2net.onnx", estimate_bytes=175_997_641, needed_for="Imagen→3D",
    ),
    Component(
        id="esrgan", kind="url", name="Real-ESRGAN x4 — texturas 4K/8K",
        description="Escala las texturas UV con IA (≈3 GB de VRAM, por bloques).",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        dest="upscale/RealESRGAN_x4plus.pth", estimate_bytes=67_040_989, needed_for="Mejorar textura",
    ),
    Component(
        id="unirig", kind="env", name="UniRig — rig con IA para cualquier forma",
        description="Esqueleto y pesos automáticos para animales, criaturas, robots u objetos (≈8 GB de VRAM). "
                    "Se instala en su propio entorno (.venv_unirig) con Python 3.11.",
        estimate_bytes=int(6.5 * GB), needed_for="Rig con IA", recommended=False,
        script="setup_unirig.ps1", marker=".venv_unirig/crono3d_unirig.json",
    ),
    Component(
        id="cpu", kind="env", name="Motor de IA sin GPU (CPU, lento)",
        description="Para PCs sin NVIDIA: PyTorch para CPU con TripoSR y SD-Turbo en su propio entorno "
                    "(.venv_cpu). Genera modelos reales en unos minutos, con menos detalle que en GPU.",
        estimate_bytes=int(1.3 * GB), needed_for="Imagen→3D y Texto→3D sin GPU", recommended=False,
        script="setup_cpu.ps1", marker=".venv_cpu/crono3d_cpu.json",
    ),
    Component(
        id="triposr", kind="hf", name="TripoSR — imagen a 3D en CPU",
        description="Modelo ligero (MIT) que convierte una imagen en malla texturizada sin GPU.",
        repo="stabilityai/TripoSR", include=["config.yaml", "model.ckpt"],
        estimate_bytes=int(1.68e9), needed_for="Imagen→3D sin GPU", recommended=False,
    ),
    Component(
        id="sdturbo", kind="hf", name="SD-Turbo — texto a imagen en CPU",
        description="Genera la imagen de concepto en un paso (512 px) para Texto→3D sin GPU.",
        repo="stabilityai/sd-turbo", include=["*.json", "*.txt", "*fp16.safetensors"],
        exclude=["sd_turbo*.safetensors"], estimate_bytes=int(2.6e9), needed_for="Texto→3D sin GPU",
        recommended=False,
    ),
    Component(
        id="parsing", kind="url", name="Partes de personaje — análisis de cuerpo",
        description="Reconoce pelo, casco o sombrero, cara, gafas, ropa, mochila y zapatos (SCHP, licencia MIT). "
                    "CPU o GPU.",
        url="https://storage.googleapis.com/ailia-models/human_part_segmentation/resnet-atr.onnx",
        dest="parsing/resnet-atr.onnx", estimate_bytes=266_969_729, needed_for="Separar personaje en partes",
        recommended=False,
    ),
    Component(
        id="pose", kind="url", name="Partes de personaje — esqueleto (DWPose)",
        description="Encuentra hombros, codos, muñecas, dedos, rodillas y pies para cortar brazos, manos, piernas "
                    "y pies aunque haya ropa o armadura (Apache-2.0). CPU o GPU.",
        url="https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx",
        dest="pose/dw-ll_ucoco_384.onnx", estimate_bytes=134_399_116, needed_for="Separar personaje en partes",
        recommended=False,
    ),
    Component(
        id="holopart", kind="hf", name="HoloPart — completar piezas",
        description="Reconstruye la parte oculta de cada pieza al separar (MIT, VAST-AI). "
                    "GPU, unos 8 GB de VRAM.",
        repo="VAST-AI/HoloPart", exclude=["*.md", "*.gitattributes"],
        estimate_bytes=int(3.83e9), needed_for="Completar piezas", recommended=False,
    ),
    Component(
        id="mocap", kind="url", name="Animación desde video (MediaPipe Pose)",
        description="Lee el movimiento de una persona en un video y lo pasa al esqueleto (Apache 2.0). CPU.",
        url="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/"
            "latest/pose_landmarker_heavy.task",
        dest="mocap/pose_landmarker_heavy.task", estimate_bytes=30_664_242, needed_for="Animación desde video",
    ),
    Component(
        id="vt_face", kind="url", name="VTuber — puntos de la cara (MediaPipe)",
        description="Encuentra ojos, iris, cejas y boca para separar el personaje en capas, y sigue tu cara con "
                    "la cámara en vivo: giro, parpadeo, mirada, boca y sonrisa (Apache 2.0). CPU.",
        url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/"
            "latest/face_landmarker.task",
        dest="vtuber/face_landmarker.task", estimate_bytes=3_758_596, needed_for="VTuber 2D y en vivo",
    ),
    Component(
        id="lama", kind="url", name="VTuber — relleno con IA (LaMa)",
        description="Dibuja lo que queda tapado detrás de ojos, boca, flequillo y cabeza, para que al moverse no "
                    "aparezcan huecos (Apache 2.0). CPU o GPU. Sin él se usa un relleno básico.",
        url="https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        dest="inpaint/lama_fp32.onnx", estimate_bytes=208_044_816, needed_for="VTuber 2D",
    ),
    Component(
        id="isnet_anime", kind="url", name="VTuber — quitar fondo anime (ISNet)",
        description="Recorta personajes anime e ilustraciones mejor que U²-Net (pelo fino, orejas, accesorios). "
                    "CPU o GPU.",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-anime.onnx",
        dest="rembg/isnet-anime.onnx", estimate_bytes=176_069_933, needed_for="VTuber 2D",
        recommended=False,
    ),
    Component(
        id="animagine", kind="hf", name="VTuber — Animagine XL 4.0 (personajes anime)",
        description="Dibuja personajes anime de mucha calidad para tu VTuber (fp16, ~8 GB de VRAM, 28 pasos). "
                    "Solo GPU; sin él se usa SDXL-Turbo. Licencia CreativeML OpenRAIL++-M.",
        repo="cagliostrolab/animagine-xl-4.0",
        include=["model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*", "tokenizer/*",
                 "tokenizer_2/*", "unet/*", "vae/*"],
        estimate_bytes=int(6.94e9), needed_for="Crear personaje VTuber (GPU)", recommended=False,
    ),
    Component(
        id="blender", kind="blender", name="Blender 4.2 LTS (portable)",
        description="Se usa sin ventana para exportar FBX, retopología a quads y rig.",
        estimate_bytes=int(0.42 * GB), needed_for="FBX, Remesh quads, Rig",
    ),
]


def by_id(cid: str) -> Component:
    return next(c for c in CATALOG if c.id == cid)


# --------------------------------------------------------------- tamaños
def _match(path: str, comp: Component) -> bool:
    if comp.include and not any(fnmatch.fnmatch(path, p) for p in comp.include):
        return False
    return not any(fnmatch.fnmatch(path, p) for p in comp.exclude)


def resolve(comp: Component, client: httpx.Client, token: str = "") -> None:
    """Rellena comp.files y comp.size_bytes consultando el origen."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        if comp.kind == "hf":
            r = client.get(f"{HF}/api/models/{comp.repo}/tree/main", params={"recursive": "1"},
                           headers=headers, timeout=20)
            r.raise_for_status()
            files = []
            for e in r.json():
                if e.get("type") != "file" or not _match(e["path"], comp):
                    continue
                files.append({
                    "path": e["path"], "size": int(e.get("size", 0)),
                    "url": f"{HF}/{comp.repo}/resolve/main/{e['path']}",
                    "dest": str(comp.hf_dir() / e["path"]),
                })
            comp.files = files
            comp.size_bytes = sum(f["size"] for f in files)
        elif comp.kind == "url":
            r = client.head(comp.url, follow_redirects=True, timeout=20)
            size = int(r.headers.get("content-length", comp.estimate_bytes))
            comp.files = [{"path": Path(comp.dest).name, "size": size, "url": comp.url,
                           "dest": str(MODELS_DIR / comp.dest)}]
            comp.size_bytes = size
        elif comp.kind == "blender":
            url = latest_blender_url(client)
            r = client.head(url, follow_redirects=True, timeout=20)
            size = int(r.headers.get("content-length", comp.estimate_bytes))
            comp.files = [{"path": Path(url).name, "size": size, "url": url,
                           "dest": str(TOOLS_DIR / "_downloads" / Path(url).name)}]
            comp.size_bytes = size
        comp.size_error = ""
    except Exception as exc:  # noqa: BLE001
        comp.size_error = f"Sin conexión: se muestra un tamaño estimado ({exc.__class__.__name__})"


# Servidor oficial y espejos oficiales (algunas redes bloquean download.blender.org).
BLENDER_MIRRORS = [
    "https://download.blender.org/release/Blender4.2/",
    "https://mirrors.ocf.berkeley.edu/blender/release/Blender4.2/",
    "https://mirror.clarkson.edu/blender/release/Blender4.2/",
]


def latest_blender_url(client: httpx.Client) -> str:
    last: Exception | None = None
    for base in BLENDER_MIRRORS:
        try:
            html = client.get(base, timeout=20).text
        except Exception as exc:  # noqa: BLE001
            last = exc
            continue
        found = sorted(set(re.findall(r"blender-4\.2\.(\d+)-windows-x64\.zip", html)), key=int)
        if found:
            return f"{base}blender-4.2.{found[-1]}-windows-x64.zip"
    raise RuntimeError(f"No encontré Blender 4.2 para Windows ({last.__class__.__name__ if last else 'sin versiones'})")


def find_portable_blender() -> str | None:
    hits = sorted(TOOLS_DIR.glob("blender-*/blender.exe"))
    return str(hits[-1]) if hits else None


def system_blender() -> str | None:
    found = shutil.which("blender")
    if found:
        return found
    hits = sorted(Path(r"C:\Program Files\Blender Foundation").glob("Blender*/blender.exe"))
    return str(hits[-1]) if hits else None


# ------------------------------------------------------ requisitos del PC
@dataclass
class Check:
    name: str
    status: str  # "ok" | "warn" | "fail"
    detail: str
    link: str = ""
    link_label: str = "Descargar"


def _run(cmd: list[str], timeout: float = 10) -> str:
    try:
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              creationflags=flags).stdout.strip()
    except Exception:
        return ""


def _ram_gb() -> float:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullTotalPhys / GB


def path_ok(p: Path) -> bool:
    """exists() que no truena si el disco no está o Windows niega el acceso (memoria USB quitada)."""
    try:
        return Path(p).exists()
    except OSError:
        return False


def models_dir_problem() -> str:
    """Texto del problema si la carpeta de modelos no se puede usar; vacío si está bien."""
    try:
        MODELS_DIR.exists()
        shutil.disk_usage(MODELS_DIR.anchor or MODELS_DIR)
    except OSError:
        return (f"No puedo abrir {MODELS_DIR}. ¿Está conectada la memoria o el disco? "
                "Conéctalo y reinicia la app, o elige otra carpeta.")
    return ""


def free_disk_bytes(path: Path | None = None) -> int:
    """Espacio libre; 0 si el disco no está o no se puede leer."""
    p = Path(path or MODELS_DIR)
    try:
        while not p.exists() and p.parent != p:
            p = p.parent
        return shutil.disk_usage(p).free
    except OSError:
        return 0


def folder_size(path: Path) -> int:
    total = 0
    for f in Path(path).rglob("*"):
        try:
            if f.is_file() and not f.is_symlink():
                total += f.stat().st_size
        except OSError:
            pass
    return total


def find_nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    cuda = os.environ.get("CUDA_PATH")
    if cuda and (Path(cuda) / "bin" / "nvcc.exe").exists():
        return str(Path(cuda) / "bin" / "nvcc.exe")
    hits = sorted(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob("v*/bin/nvcc.exe"))
    return str(hits[-1]) if hits else None


# CUDA que instala la app: acepta el compilador de Visual Studio 2022 actual (MSVC 14.4x).
# CUDA 12.4 sólo acepta hasta MSVC 14.39 y las Build Tools 2022 de hoy traen 14.44.
CUDA_VERSION = "12.6"
CUDA_URL = "https://developer.nvidia.com/cuda-12-6-3-download-archive"


def cuda_version(nvcc: str) -> str:
    ver = re.search(r"release ([\d.]+)", _run([nvcc, "--version"]))
    return ver.group(1) if ver else ""


def cuda_max_msvc(cuda_ver: str) -> int:
    """Último MSVC 14.xx que acepta esta versión de CUDA (su host_config.h rechaza los más nuevos)."""
    try:
        major, minor = (int(x) for x in cuda_ver.split(".")[:2])
    except ValueError:
        return 49
    return 39 if (major, minor) <= (12, 4) else 49


def vs_install_path() -> str:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.exists():
        return ""
    return _run([str(vswhere), "-latest", "-products", "*", "-requires",
                 "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"])


def msvc_toolsets(vs_path: str) -> list[str]:
    """Versiones de MSVC instaladas en ese Visual Studio (p. ej. ['14.44.35207', '14.51.36231'])."""
    base = Path(vs_path) / "VC" / "Tools" / "MSVC" if vs_path else None
    if not base or not base.is_dir():
        return []
    vers = [d.name for d in base.iterdir() if d.is_dir() and re.fullmatch(r"14\.\d+\.\d+", d.name)]
    return sorted(vers, key=lambda v: tuple(int(x) for x in v.split(".")))


def compatible_toolset(cuda_ver: str, toolsets: list[str]) -> str | None:
    """El MSVC más nuevo que esta CUDA acepta, o None."""
    top = cuda_max_msvc(cuda_ver)
    ok = [t for t in toolsets if int(t.split(".")[1]) <= top]
    return ok[-1] if ok else None


@dataclass
class CudaReport:
    nvcc: str | None
    version: str
    vs_path: str
    toolsets: list[str]
    toolset: str | None  # el MSVC con el que se compilará

    @property
    def ready(self) -> bool:
        return bool(self.nvcc and self.version and self.toolset)


def cuda_report() -> CudaReport:
    nvcc = find_nvcc()
    ver = cuda_version(nvcc) if nvcc else ""
    vs = vs_install_path()
    tools = msvc_toolsets(vs)
    return CudaReport(nvcc, ver, vs, tools, compatible_toolset(ver, tools) if ver else None)


def torch_report() -> str:
    """PyTorch del motor de IA: 'versión cuda disponible nombre_gpu' (tarda unos segundos)."""
    if not VENV_PY.exists():
        return ""
    return _run([str(VENV_PY), "-c",
                 "import torch;print(torch.__version__, torch.version.cuda or '-', torch.cuda.is_available(), "
                 "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"], timeout=90)


def system_checks() -> list[Check]:
    checks: list[Check] = []

    smi = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe"
                                         if Path(r"C:\Windows\System32\nvidia-smi.exe").exists() else None)
    gpu = _run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]) if smi else ""
    if gpu:
        name, mem, drv = [x.strip() for x in gpu.splitlines()[0].split(",")]
        vram = float(mem) / 1024
        st = "ok" if vram >= 11.5 else ("warn" if vram >= 7.5 else "fail")
        tier = "24 GB: modelos cargados juntos, octree 512, texturas 8K" if vram >= 20 else             "16 GB: sin descarga a RAM, octree 384" if vram >= 14 else "12 GB" if vram >= 10 else "8 GB"
        checks.append(Check("GPU NVIDIA", st, f"{name} · {vram:.0f} GB VRAM · driver {drv} · perfil {tier}"
                            + ("" if st == "ok" else " (se recomiendan 12 GB)"),
                            "https://www.nvidia.com/es-la/drivers/", "Drivers"))
    else:
        checks.append(Check("GPU NVIDIA", "fail",
                            "No se detectó GPU NVIDIA. La app funcionará sólo en modo simulado.",
                            "https://www.nvidia.com/es-la/drivers/", "Drivers"))

    cu = cuda_report()
    if not cu.nvcc:
        checks.append(Check("CUDA Toolkit", "fail",
                            f"Falta CUDA {CUDA_VERSION} (para compilar las texturas). Pulsa «Verificar CUDA».",
                            CUDA_URL))
    elif cu.toolset:
        checks.append(Check("CUDA Toolkit", "ok", f"CUDA {cu.version} · compila con MSVC {cu.toolset}", CUDA_URL))
    else:
        why = (f"ninguna versión de MSVC instalada ({', '.join(cu.toolsets)}) sirve: CUDA {cu.version} acepta "
               f"hasta la 14.{cuda_max_msvc(cu.version)}") if cu.toolsets else "falta Visual Studio C++"
        checks.append(Check("CUDA Toolkit", "warn",
                            f"CUDA {cu.version or '?'}, pero {why}. Pulsa «Verificar CUDA».", CUDA_URL))

    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    vs = _run([str(vswhere), "-latest", "-products", "*", "-requires",
               "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "displayName"]) \
        if vswhere.exists() else ""
    checks.append(Check("Visual Studio C++", "ok" if vs else "fail",
                        vs or "Faltan las herramientas C++ (Build Tools 2022).",
                        "https://visualstudio.microsoft.com/es/visual-cpp-build-tools/"))

    git = _run(["git", "--version"]) if shutil.which("git") else ""
    checks.append(Check("Git", "ok" if git else "fail", git or "No instalado",
                        "https://git-scm.com/download/win"))

    ram = _ram_gb()
    checks.append(Check("Memoria RAM", "ok" if ram >= 31 else ("warn" if ram >= 15 else "fail"),
                        f"{ram:.0f} GB" + ("" if ram >= 31 else " (se recomiendan 32 GB para texturas)")))

    free = free_disk_bytes() / GB
    checks.append(Check("Espacio en disco", "ok" if free >= 60 else ("warn" if free >= 30 else "fail"),
                        f"{free:.0f} GB libres en {MODELS_DIR.drive or MODELS_DIR} (disco de la carpeta de modelos; "
                        "todo instalado ocupa ~45 GB)"))

    bl = find_portable_blender() or system_blender()
    checks.append(Check("Blender", "ok" if bl else "warn",
                        bl or "No instalado: puedes descargar la versión portable abajo."))
    return checks


def write_hf_marker(comp: Component) -> None:
    comp.hf_dir().mkdir(parents=True, exist_ok=True)
    (comp.hf_dir() / f".crono3d_{comp.id}.json").write_text(
        json.dumps({"files": [f["path"] for f in comp.files], "bytes": comp.size_bytes}), encoding="utf-8")
