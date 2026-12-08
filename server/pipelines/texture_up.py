"""Mejorar textura: escala la textura UV a 2K/4K/8K y deriva mapas PBR.

Pasos:
1. Saca la textura base del modelo.
2. Rellena los huecos entre islas UV con el color vecino (evita costuras al escalar).
3. Escala: Real-ESRGAN x4 en GPU (por bloques, cabe en 12 GB) o Lanczos + nitidez en CPU.
4. Deriva normal, rugosidad y metálico desde la textura (estimados, no escaneados).
5. Guarda un GLB con los mapas (JPEG, para que pese poco) y los PNG a calidad completa
   en textures/ para usarlos en Unreal o Blender.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

from .. import config
from ..gpu import gpu_info
from ..meshio_utils import load_mesh

Image.MAX_IMAGE_PIXELS = None  # las texturas 8K superan el límite por defecto de PIL

ESRGAN_FILE = config.MODELS_DIR / "upscale" / "RealESRGAN_x4plus.pth"


# --------------------------------------------------------------- extracción
def base_texture(mesh: trimesh.Trimesh) -> tuple[Image.Image, np.ndarray]:
    vis = mesh.visual
    if not isinstance(vis, trimesh.visual.TextureVisuals) or vis.uv is None:
        raise ValueError("El modelo no tiene UV ni textura. Texturízalo primero (pestaña Textura).")
    mat = vis.material
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if img is None:
        raise ValueError("El modelo no tiene textura base. Texturízalo primero (pestaña Textura).")
    return img.convert("RGBA"), np.asarray(vis.uv, dtype=np.float64)


def uv_mask(mesh: trimesh.Trimesh, uv: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Píxeles que alguna cara usa (True) en una textura de `size`."""
    w, h = size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    px = np.column_stack([uv[:, 0] % 1.0 * (w - 1), (1.0 - uv[:, 1] % 1.0) * (h - 1)])
    for f in mesh.faces:
        draw.polygon([tuple(px[i]) for i in f], fill=255)
    m = np.asarray(mask) > 0
    return ndimage.binary_dilation(m, iterations=2)


def pad_islands(img: Image.Image, mask: np.ndarray) -> Image.Image:
    """Rellena lo que está fuera de las islas UV con el píxel útil más cercano."""
    if mask.all() or not mask.any():
        return img
    arr = np.asarray(img)
    _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    return Image.fromarray(arr[iy, ix], img.mode)


# ------------------------------------------------------------------ escalado
def upscale_cpu(img: Image.Image, target: int) -> Image.Image:
    w, h = img.size
    scale = target / max(w, h)
    out = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    if scale > 1:
        out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2))
    return out


def upscale_esrgan(img: Image.Image, target: int, tile: int = 512, overlap: int = 32,
                   device: str | None = None) -> Image.Image:
    """Real-ESRGAN x4 por bloques (≈2–3 GB de VRAM con tile=512 en fp16)."""
    import torch  # type: ignore
    from spandrel import ModelLoader  # type: ignore

    if not ESRGAN_FILE.exists():
        raise RuntimeError("Falta Real-ESRGAN. Descárgalo en Requisitos.")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = ModelLoader().load_from_file(str(ESRGAN_FILE)).model.to(device, dtype).eval()
    scale = 4
    rgb = img.convert("RGB")
    alpha = img.getchannel("A") if img.mode == "RGBA" else None
    x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div(255).unsqueeze(0)
    _, _, h, w = x.shape
    out = torch.zeros((1, 3, h * scale, w * scale))
    step = tile - overlap * 2
    with torch.no_grad():
        for y0 in range(0, h, step):
            for x0 in range(0, w, step):
                ya, xa = max(y0 - overlap, 0), max(x0 - overlap, 0)
                yb, xb = min(y0 + step + overlap, h), min(x0 + step + overlap, w)
                patch = x[:, :, ya:yb, xa:xb].to(device, dtype)
                res = model(patch).float().clamp(0, 1).cpu()
                cy, cx = (y0 - ya) * scale, (x0 - xa) * scale
                ch = (min(y0 + step, h) - y0) * scale
                cw = (min(x0 + step, w) - x0) * scale
                out[:, :, y0 * scale:y0 * scale + ch, x0 * scale:x0 * scale + cw] = \
                    res[:, :, cy:cy + ch, cx:cx + cw]
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    up = Image.fromarray((out[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    if alpha is not None:
        up.putalpha(alpha.resize(up.size, Image.LANCZOS))
    # Ajuste final a la resolución exacta pedida.
    if max(up.size) != target:
        up = upscale_cpu(up, target) if max(up.size) < target else up.resize(
            (round(up.width * target / max(up.size)), round(up.height * target / max(up.size))), Image.LANCZOS)
    return up


def upscale(img: Image.Image, target: int, use_gpu: bool) -> tuple[Image.Image, str]:
    if max(img.size) >= target:
        return img.resize((target, round(img.height * target / img.width)), Image.LANCZOS), "reducción"
    if use_gpu and ESRGAN_FILE.exists():
        # x4 por pasada; si hace falta más (1K→8K), una segunda pasada.
        cur = img
        while max(cur.size) < target:
            from .. import profiles

            cur = upscale_esrgan(cur, min(target, max(cur.size) * 4), tile=profiles.get("esrgan_tile"))
        return cur, "Real-ESRGAN"
    return upscale_cpu(img, target), "Lanczos (sin GPU)"


# ---------------------------------------------------------------- mapas PBR
def _gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float32) / 255.0


def normal_map(img: Image.Image, strength: float = 2.0) -> Image.Image:
    """Normal map (convención OpenGL, +Y arriba, como glTF y Blender) desde el detalle de la textura."""
    g = _gray(img)
    scale = max(g.shape) / 2048.0  # mismo aspecto en 2K, 4K u 8K
    detail = g - ndimage.gaussian_filter(g, sigma=12 * scale)
    height = ndimage.gaussian_filter(detail, sigma=0.8 * scale)
    dx = ndimage.sobel(height, axis=1) * strength
    dy = ndimage.sobel(height, axis=0) * strength
    nz = np.ones_like(dx)
    inv = 1.0 / np.sqrt(dx * dx + dy * dy + 1.0)
    rgb = np.stack([(-dx * inv + 1) * 0.5, (dy * inv + 1) * 0.5, (nz * inv + 1) * 0.5], axis=-1)
    return Image.fromarray((rgb * 255).round().astype(np.uint8), "RGB")


def roughness_map(img: Image.Image, base: float = 0.75) -> Image.Image:
    g = _gray(img)
    scale = max(g.shape) / 2048.0
    local = ndimage.gaussian_filter(g, sigma=6 * scale)
    # Zonas más claras y lisas = un poco más brillantes; detalle fino = más rugoso.
    variance = np.abs(g - local)
    rough = base - 0.25 * (local - local.mean()) + 1.5 * variance
    return Image.fromarray((np.clip(rough, 0.05, 1.0) * 255).astype(np.uint8), "L")


def orm_map(rough: Image.Image, metallic: float) -> Image.Image:
    """Textura metallicRoughness de glTF: R=oclusión, G=rugosidad, B=metálico."""
    w, h = rough.size
    r = Image.new("L", (w, h), 255)
    b = Image.new("L", (w, h), int(np.clip(metallic, 0, 1) * 255))
    return Image.merge("RGB", (r, rough, b))


def _as_jpeg(img: Image.Image, path: Path, quality: int = 92) -> Image.Image:
    img.convert("RGB").save(path, "JPEG", quality=quality)
    out = Image.open(path)  # format == "JPEG": trimesh lo incrusta como JPEG
    out.load()  # lee y suelta el archivo (en Windows si no, no se puede borrar)
    return out


# --------------------------------------------------------------------- run
def run(ctx, mesh_path: Path, params: dict, use_gpu: bool) -> Path:
    target = int(params.get("resolution", 4096))
    if target not in (2048, 4096, 8192):
        raise ValueError("Resolución no válida: usa 2048, 4096 u 8192")
    gen_normal = bool(params.get("normal", True))
    gen_rough = bool(params.get("roughness", True))
    metallic = float(params.get("metallic", 0.0))
    strength = float(params.get("normal_strength", 2.0))

    ctx.progress(0.05, "Leyendo textura")
    mesh = load_mesh(mesh_path)
    src, uv = base_texture(mesh)
    ctx.progress(0.12, f"Rellenando bordes de las islas UV ({src.width}×{src.height})")
    src = pad_islands(src, uv_mask(mesh, uv, src.size))

    can_gpu = use_gpu and gpu_info().get("cuda", False)
    ctx.progress(0.2, f"Escalando a {target}×{target}…")
    big, method = upscale(src, target, can_gpu)

    texdir = ctx.dir / "textures"
    texdir.mkdir(exist_ok=True)
    res = f"{target // 1024}k"
    ctx.progress(0.6, "Guardando textura base")
    base_png = texdir / f"T_BaseColor_{res}.png"
    big.save(base_png, optimize=False, compress_level=3)
    ctx.add_output("tex_basecolor", base_png)

    material_kw = {"baseColorTexture": _as_jpeg(big, texdir / "_glb_base.jpg"),
                   "metallicFactor": 1.0 if gen_rough else metallic, "roughnessFactor": 1.0}
    if gen_normal:
        ctx.progress(0.7, "Generando normal map")
        nrm = normal_map(big, strength)
        p = texdir / f"T_Normal_{res}.png"
        nrm.save(p, compress_level=3)
        ctx.add_output("tex_normal", p)
        material_kw["normalTexture"] = _as_jpeg(nrm, texdir / "_glb_normal.jpg", 95)
    if gen_rough:
        ctx.progress(0.82, "Generando rugosidad y metálico")
        rough = roughness_map(big)
        p = texdir / f"T_Roughness_{res}.png"
        rough.save(p, compress_level=3)
        ctx.add_output("tex_roughness", p)
        orm = orm_map(rough, metallic)
        p = texdir / f"T_ORM_{res}.png"  # R=AO, G=Roughness, B=Metallic (UE5 lo usa directo)
        orm.save(p, compress_level=3)
        ctx.add_output("tex_orm", p)
        material_kw["metallicRoughnessTexture"] = _as_jpeg(orm, texdir / "_glb_orm.jpg", 95)
    else:
        material_kw["roughnessFactor"] = 0.8

    ctx.progress(0.92, "Armando el modelo")
    out_mesh = mesh.copy()
    out_mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.PBRMaterial(doubleSided=True, **material_kw))
    out = ctx.dir / f"model_{res}.glb"
    out_mesh.export(str(out), file_type="glb")
    for tmp in texdir.glob("_glb_*.jpg"):
        tmp.unlink(missing_ok=True)
    ctx.job.params["_texture_method"] = method
    ctx.job.params["_texture_size"] = list(big.size)
    return out

