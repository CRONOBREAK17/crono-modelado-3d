"""Completar piezas con IA: HoloPart (VAST-AI, MIT) reconstruye la parte oculta de cada pieza.

Ejemplo: al separar un personaje, el torso tiene un hueco donde iba el brazo y la pierna está
cortada bajo la falda. HoloPart mira la pieza y el modelo entero y genera la pieza completa y
cerrada. Necesita GPU (unos 8 GB de VRAM en fp16). Sin GPU la app tapa los cortes con
character_parts.cap_holes (rápido, pero no inventa lo que no se ve).

El código de HoloPart va en third_party/HoloPart. Sus dependencias torch_cluster y diso son
extensiones compiladas: aquí se cambian por versiones en PyTorch puro (ver _install_shims), así
no hay que compilar nada en la PC sin internet.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import trimesh

from .. import config

CODE = config.ROOT / "third_party" / "HoloPart"
REPO = "VAST-AI/HoloPart"
SAMPLES = 20480
PART_SCALE = 0.7  # igual que scripts/inference_holopart.py


def weights_dir() -> Path:
    return config.MODELS_DIR / REPO


def ready() -> bool:
    w = weights_dir()
    return (CODE / "holopart").is_dir() and (w / "model_index.json").is_file() and \
        (w / "transformer" / "diffusion_pytorch_model.safetensors").is_file()


def _install_shims() -> None:
    """torch_cluster.nearest/fps y diso.DiffDMC en PyTorch puro (sólo lo que usa HoloPart)."""
    import torch

    if "torch_cluster" not in sys.modules:
        tc = types.ModuleType("torch_cluster")

        def nearest(x, y, batch_x=None, batch_y=None):
            out = torch.empty(len(x), dtype=torch.long, device=x.device)
            for i in range(0, len(x), 4096):
                out[i:i + 4096] = torch.cdist(x[i:i + 4096].float(), y.float()).argmin(1)
            return out

        def fps(src, batch=None, ratio=0.5, random_start=True):
            if batch is None:
                batch = torch.zeros(len(src), dtype=torch.long, device=src.device)
            picked = []
            for b in torch.unique(batch):
                idx = torch.nonzero(batch == b).flatten()
                p = src[idx].float()
                k = max(1, int(np.ceil(len(p) * ratio)))
                sel = torch.empty(k, dtype=torch.long, device=src.device)
                far = int(torch.randint(len(p), (1,))) if random_start else 0
                dist = torch.full((len(p),), float("inf"), device=src.device)
                for j in range(k):
                    sel[j] = far
                    dist = torch.minimum(dist, ((p - p[far]) ** 2).sum(1))
                    far = int(dist.argmax())
                picked.append(idx[sel])
            return torch.cat(picked)

        tc.nearest, tc.fps = nearest, fps
        sys.modules["torch_cluster"] = tc
    if "diso" not in sys.modules:
        di = types.ModuleType("diso")

        class DiffDMC:  # sólo lo usa el decodificador «flash», que aquí no se usa
            def __init__(self, *a, **k):
                raise RuntimeError("diso no está instalado: se usa marching cubes de scikit-image")

        di.DiffDMC = DiffDMC
        sys.modules["diso"] = di
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))


_PIPE: dict = {}


def load(device: str = "cuda"):
    import torch

    _install_shims()
    key = device
    if key not in _PIPE:
        from holopart.pipelines.pipeline_holopart import HoloPartPipeline

        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        _PIPE.clear()
        _PIPE[key] = HoloPartPipeline.from_pretrained(str(weights_dir())).to(device, dtype)
    return _PIPE[key]


def _cond(parts: list[trimesh.Trimesh], seed: int):
    """Igual que prepare_data de HoloPart: nube de cada pieza, del todo y máscara de la pieza en el todo."""
    import torch

    rng = np.random.default_rng(seed)
    part_c, local_c, centers, scales, pcd = [], [], [], [], []
    for i, p in enumerate(parts):
        pts, fi = trimesh.sample.sample_surface(p, SAMPLES, seed=int(rng.integers(1 << 30)))
        nor = p.face_normals[fi]
        pcd.append(np.c_[pts, np.full(len(pts), i)])
        c = torch.from_numpy(np.c_[pts, nor]).float()
        loc = c.clone()
        lo, hi = loc[:, :3].min(0)[0], loc[:, :3].max(0)[0]
        center = (lo + hi) / 2
        loc[:, :3] -= center
        scale = float(loc[:, :3].abs().max() / (0.95 * PART_SCALE)) or 1.0
        loc[:, :3] /= scale
        part_c.append(c); local_c.append(loc); centers.append(center.numpy()); scales.append(scale)
    whole = trimesh.util.concatenate(parts)
    pts, fi = trimesh.sample.sample_surface(whole, SAMPLES, seed=int(rng.integers(1 << 30)))
    nor = whole.face_normals[fi]
    allp = np.concatenate(pcd)
    from scipy.spatial import cKDTree

    owner = allp[cKDTree(allp[:, :3]).query(pts)[1], 3]
    whole_c = [torch.from_numpy(np.c_[pts, nor, (owner == i).astype(np.float32)]).float() for i in range(len(parts))]
    return torch.stack(whole_c), torch.stack(part_c), torch.stack(local_c), centers, scales


def complete(parts: list[trimesh.Trimesh], steps: int = 25, guidance: float = 3.5, seed: int = 42,
             device: str = "cuda", octree_depth: int = 8, progress=None) -> list[trimesh.Trimesh]:
    """Devuelve cada pieza completa y cerrada, en la misma posición y escala que la original."""
    import torch

    pipe = load(device)
    from holopart.inference_utils import hierarchical_extract_geometry

    # HoloPart trabaja con el objeto dentro del cubo [-1, 1].
    whole = trimesh.util.concatenate(parts)
    lo, hi = whole.bounds
    mid, half = (lo + hi) / 2, float(max(hi - lo)) / 2 or 1.0
    norm = 0.95 / half
    unit = [trimesh.Trimesh((p.vertices - mid) * norm, p.faces, process=False) for p in parts]
    whole_c, part_c, local_c, centers, scales = _cond(unit, seed)
    dtype = pipe.transformer.dtype
    out = []
    for i in range(len(unit)):
        if progress:
            progress(i / len(unit), f"Completando pieza {i + 1} de {len(unit)} con HoloPart")
        with torch.no_grad():
            lat = pipe(part_surface=part_c[i:i + 1].to(device, dtype), whole_surface=whole_c[i:i + 1].to(device, dtype),
                       part_local_surface=local_c[i:i + 1].to(device, dtype), num_inference_steps=steps,
                       guidance_scale=guidance, generator=torch.Generator(device=device).manual_seed(seed),
                       output_type="latent").samples
            geo = hierarchical_extract_geometry(
                lambda x: pipe.vae.decode(lat, sampled_points=x).sample, device,
                bounds=(-1.05, -1.05, -1.05, 1.05, 1.05, 1.05), dense_octree_depth=octree_depth,
                hierarchical_octree_depth=octree_depth + 1)
        meshes = [trimesh.Trimesh(v.astype(np.float32), f) for v, f in geo if v is not None and len(f)]
        if not meshes:
            out.append(parts[i])  # el modelo no devolvió nada: se queda la pieza original
            continue
        m = trimesh.util.concatenate(meshes)
        m.apply_scale(scales[i])
        m.apply_translation(centers[i])
        m.vertices = m.vertices / norm + mid
        if len(m.faces) > 20000:
            import fast_simplification

            v, f = fast_simplification.simplify(m.vertices, m.faces, target_reduction=1 - 20000 / len(m.faces))
            m = trimesh.Trimesh(v, f)
        out.append(m)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return out
