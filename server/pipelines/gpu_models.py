"""Adaptadores a los modelos reales (sólo PC con GPU NVIDIA).

Cada adaptador importa sus dependencias dentro de la función, así el
servidor arranca aunque falten. Los repos de los modelos se clonan en
`vendor/` con setup_gpu.ps1.

Las firmas de las APIs siguen los README oficiales; se marcan con
"VALIDAR" los puntos que hay que confirmar en la primera corrida real.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .. import config, profiles
from ..gpu import free_vram

VENDOR = config.ROOT / "vendor"

# Modelos cargados. Con 12 GB sólo uno a la vez; con el perfil de 24 GB se quedan
# en VRAM mientras quepan (ver server/profiles.py).
_CACHE: dict[str, object] = {}


def _use_vendor(name: str) -> None:
    path = VENDOR / name
    if not path.exists():
        raise RuntimeError(
            f"No encuentro {path}. Ejecuta setup_gpu.ps1 en la PC con la RTX para clonar los modelos."
        )
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _free_gb() -> float:
    try:
        import torch  # type: ignore

        return torch.cuda.mem_get_info()[0] / 1024**3
    except Exception:  # noqa: BLE001
        return 0.0


def _get(key: str, loader):
    if key not in _CACHE:
        need = profiles.MODEL_GB.get(key, 8) + 1.5  # margen para la inferencia
        if not (profiles.get("keep_models") and _CACHE and _free_gb() >= need):
            # Descarga los demás modelos antes de cargar uno nuevo.
            _CACHE.clear()
            free_vram()
        _CACHE[key] = loader()
    return _CACHE[key]


def unload_all(force: bool = False) -> None:
    """Libera la VRAM entre pasos. Con el perfil de 24 GB los modelos se quedan
    cargados (sólo se vacía la caché de CUDA), salvo con force=True."""
    if force or not profiles.get("keep_models"):
        _CACHE.clear()
    free_vram()


# --------------------------------------------------------------------- fondo
def remove_background(image_path: Path, out_path: Path) -> Path:
    from PIL import Image

    img = Image.open(image_path)
    if img.mode == "RGBA" and img.getextrema()[3][0] < 250:
        img.save(out_path)
        return out_path
    from rembg import remove  # type: ignore

    remove(img.convert("RGB")).save(out_path)
    return out_path


# --------------------------------------------------------- Hunyuan3D forma
def hunyuan_shape(image_path: Path, out_path: Path, variant: str = "2.1",
                  steps: int = 30, octree_resolution: int = 256, seed: int = 1234) -> Path:
    import torch  # type: ignore
    from PIL import Image

    image = Image.open(image_path).convert("RGBA")
    if variant == "2.1":
        _use_vendor("Hunyuan3D-2.1")
        _use_vendor("Hunyuan3D-2.1/hy3dshape")

        def load():
            from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore

            return Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")

        pipe = _get("hy21_shape", load)
    else:  # "2mini": ~6 GB, más rápido
        _use_vendor("Hunyuan3D-2")

        def load():
            from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore

            return Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                "tencent/Hunyuan3D-2mini", subfolder="hunyuan3d-dit-v2-mini", use_safetensors=True
            )

        pipe = _get("hy2mini_shape", load)

    generator = torch.Generator(device="cuda").manual_seed(seed)
    mesh = pipe(
        image=image,
        num_inference_steps=steps,
        octree_resolution=octree_resolution,
        num_chunks=profiles.get("num_chunks"),
        generator=generator,
    )[0]
    mesh.export(str(out_path))
    return out_path


# ------------------------------------------- Hunyuan3D forma con varias vistas
MV_REPO, MV_SUB = "tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv"


def mv_ready() -> bool:
    """¿Está descargado Hunyuan3D-2mv? (Requisitos → «Hunyuan3D 2mv — varias vistas»)."""
    return any((config.MODELS_DIR / MV_REPO / MV_SUB).glob("*.safetensors"))


def hunyuan_shape_mv(views: dict, out_path: Path, steps: int = 30, octree_resolution: int = 256,
                     seed: int = 1234) -> Path:
    """Forma desde varias fotos (claves front, left, back, right; front obligatoria). ~6-8 GB de VRAM."""
    import torch  # type: ignore
    from PIL import Image

    _use_vendor("Hunyuan3D-2")

    def load():
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore

        return Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(MV_REPO, subfolder=MV_SUB, use_safetensors=True)

    pipe = _get("hy2mv_shape", load)
    # El orden importa para el modelo: frente, izquierda, atrás, derecha.
    images = {k: Image.open(views[k]).convert("RGBA") for k in ("front", "left", "back", "right") if k in views}
    generator = torch.Generator(device="cuda").manual_seed(seed)
    mesh = pipe(image=images, num_inference_steps=steps, octree_resolution=octree_resolution,
                num_chunks=profiles.get("num_chunks"), generator=generator, output_type="trimesh")[0]
    mesh.export(str(out_path))
    return out_path


# ------------------------------------------------------- Hunyuan3D textura
def hunyuan_paint(mesh_path: Path, image_path: Path, out_path: Path) -> Path:
    """Textura con Hunyuan3D-2 paint + offload a CPU (la 2.1 pide ~21 GB)."""
    from PIL import Image

    _use_vendor("Hunyuan3D-2")

    def load():
        from hy3dgen.texgen import Hunyuan3DPaintPipeline  # type: ignore

        pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
        if profiles.get("low_vram") and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()  # VALIDAR: nombre en la versión clonada
        return pipe

    import trimesh

    pipe = _get("hy2_paint", load)
    mesh = trimesh.load(str(mesh_path), force="mesh")
    textured = pipe(mesh, image=Image.open(image_path).convert("RGBA"))
    textured.export(str(out_path))
    return out_path


# ---------------------------------------------------------- Stable Fast 3D
def sf3d(image_path: Path, out_path: Path, texture_resolution: int = 1024) -> Path:
    """Vista previa rápida con textura (~6 GB). Requiere aceptar la licencia en HF."""
    import torch  # type: ignore
    from PIL import Image

    _use_vendor("stable-fast-3d")

    def load():
        from sf3d.system import SF3D  # type: ignore

        model = SF3D.from_pretrained(
            config.local_model("stabilityai/stable-fast-3d"), config_name="config.yaml",
            weight_name="model.safetensors",
        )
        return model.to("cuda").eval()

    model = _get("sf3d", load)
    from sf3d.utils import resize_foreground  # type: ignore

    image = resize_foreground(Image.open(image_path).convert("RGBA"), 0.85)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        mesh, _ = model.run_image(image, bake_resolution=texture_resolution, remesh="none")
    mesh.export(str(out_path), include_normals=True)
    return out_path


# ----------------------------------------------------------- texto a imagen
def text_to_image(prompt: str, out_path: Path, seed: int = 1234) -> Path:
    import torch  # type: ignore

    def load():
        from diffusers import AutoPipelineForText2Image  # type: ignore

        pipe = AutoPipelineForText2Image.from_pretrained(
            config.local_model("stabilityai/sdxl-turbo"), torch_dtype=torch.float16, variant="fp16"
        )
        return pipe.to("cuda")

    pipe = _get("sdxl_turbo", load)
    full_prompt = (
        f"{prompt}, single object, centered, full view, 3D game asset render, "
        "plain white background, soft studio lighting, high detail"
    )
    generator = torch.Generator(device="cuda").manual_seed(seed)
    image = pipe(
        prompt=full_prompt, num_inference_steps=4, guidance_scale=0.0,
        width=768, height=768, generator=generator,
    ).images[0]
    image.save(out_path)
    return out_path


ANIME_REPO = "cagliostrolab/animagine-xl-4.0"
VTUBER_POS = ("1girl, solo, upper body, looking at viewer, facing viewer, front view, symmetrical, "
              "both eyes visible, mouth closed, hair not covering eyes, simple white background, "
              "masterpiece, high score, great score, absurdres")
VTUBER_NEG = ("lowres, bad anatomy, bad hands, text, error, missing fingers, cropped, worst quality, "
              "low quality, low score, bad score, average score, signature, watermark, username, blurry, "
              "profile, side view, from side, closed eyes, hand on face, hat covering face")


def anime_ready() -> bool:
    return (config.MODELS_DIR / ANIME_REPO / "model_index.json").exists()


def vtuber_image(prompt: str, out_path: Path, seed: int = 1234, model: str = "auto") -> Path:
    """Personaje para VTuber 2D: de frente, de pecho para arriba, fondo blanco.
    model: «animagine» (Animagine XL 4.0, anime, 28 pasos), «sdxl» (SDXL-Turbo, 4 pasos) o «auto»
    (Animagine si está descargado; si no, SDXL-Turbo)."""
    import torch  # type: ignore

    g = torch.Generator(device="cuda").manual_seed(seed)
    if model == "animagine" or (model == "auto" and anime_ready()):
        def load():
            from diffusers import StableDiffusionXLPipeline  # type: ignore

            pipe = StableDiffusionXLPipeline.from_pretrained(str(config.MODELS_DIR / ANIME_REPO),
                                                             torch_dtype=torch.float16, use_safetensors=True)
            pipe.enable_vae_slicing()
            return pipe.to("cuda")

        pipe = _get("animagine", load)
        img = pipe(prompt=f"{prompt}, {VTUBER_POS}", negative_prompt=VTUBER_NEG, num_inference_steps=28,
                   guidance_scale=5.0, width=896, height=1152, generator=g).images[0]
    else:
        def load():
            from diffusers import AutoPipelineForText2Image  # type: ignore

            pipe = AutoPipelineForText2Image.from_pretrained(
                config.local_model("stabilityai/sdxl-turbo"), torch_dtype=torch.float16, variant="fp16")
            return pipe.to("cuda")

        pipe = _get("sdxl_turbo", load)
        img = pipe(prompt=f"anime style, {prompt}, {VTUBER_POS}", num_inference_steps=4, guidance_scale=0.0,
                   width=768, height=768, generator=g).images[0]
    img.save(out_path)
    return out_path


def image_to_image(prompt: str, init, out_path: Path, strength: float = 0.75, seed: int = 1234) -> Path:
    """SDXL-Turbo imagen a imagen: repinta init según el texto sin perder la silueta."""
    import torch  # type: ignore

    def load():
        from diffusers import AutoPipelineForImage2Image  # type: ignore

        pipe = AutoPipelineForImage2Image.from_pretrained(
            config.local_model("stabilityai/sdxl-turbo"), torch_dtype=torch.float16, variant="fp16")
        return pipe.to("cuda")

    pipe = _get("sdxl_turbo_i2i", load)
    steps = max(2, int(np.ceil(1 / max(strength, 0.25))) + 2)
    g = torch.Generator(device="cuda").manual_seed(seed)
    img = pipe(prompt=prompt, image=init.convert("RGB").resize((768, 768)), strength=strength,
               num_inference_steps=steps, guidance_scale=0.0, generator=g).images[0]
    img.save(out_path)
    return out_path
