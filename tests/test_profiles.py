"""Perfiles de VRAM y carpeta de modelos configurable."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_tiers():
    from server import profiles

    assert profiles.tier_for(6) == "8"
    assert profiles.tier_for(11.6) == "12"  # RTX 3060 (11.6 GB reales)
    assert profiles.tier_for(15.9) == "16"
    assert profiles.tier_for(23.5) == "24"  # RTX 3090/4090
    assert profiles.tier_for(31.8) == "24"  # RTX 5090
    p24 = profiles.PROFILES["24"]
    assert p24["keep_models"] and not p24["low_vram"] and p24["octree_max"] == 512
    assert profiles.PROFILES["12"]["low_vram"] and not profiles.PROFILES["12"]["keep_models"]


def _run(code: str, env_extra: dict, tmp_path) -> dict:
    import os

    env = {k: v for k, v in os.environ.items()
           if not k.startswith("CRONO3D_") and k not in ("HF_HOME", "U2NET_HOME", "HY3DGEN_MODELS")}
    env.update({"CRONO3D_DATA": str(tmp_path / "data"), **env_extra})
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_profile_override_and_models_dir_from_settings(tmp_path):
    (tmp_path / "data").mkdir()
    models = tmp_path / "otra carpeta" / "modelos"
    (tmp_path / "data" / "settings.json").write_text(
        json.dumps({"models_dir": str(models), "vram_profile": "24"}), encoding="utf-8")
    code = ("import json; from server import config, profiles; p = profiles.active(); "
            "print(json.dumps({'models': str(config.MODELS_DIR), 'hf': __import__('os').environ['HF_HOME'], "
            "'id': p['id'], 'auto': p['auto'], 'keep': p['keep_models']}))")
    r = _run(code, {}, tmp_path)
    assert Path(r["models"]) == models and Path(r["hf"]) == models / "hf"
    assert r["id"] == "24" and not r["auto"] and r["keep"]
    # La variable de entorno manda sobre el ajuste.
    r = _run(code, {"CRONO3D_MODELS": str(tmp_path / "env"), "CRONO3D_VRAM_PROFILE": "12"}, tmp_path)
    assert Path(r["models"]) == tmp_path / "env" and r["id"] == "12"


def test_app_paths_export_models_dir(tmp_path):
    (tmp_path / "data").mkdir()
    models = tmp_path / "m"
    (tmp_path / "data" / "settings.json").write_text(json.dumps({"models_dir": str(models)}), encoding="utf-8")
    code = ("import json, os; from app import paths; from app import components as c; "
            "print(json.dumps({'dir': str(paths.MODELS_DIR), 'env': os.environ['CRONO3D_MODELS'], "
            "'auto': os.environ.get('CRONO3D_MODELS_AUTO'), 'hy': str(c.by_id('hy21').location()), "
            "'esr': str(c.by_id('esrgan').location()), 'in': c.by_id('cpu').in_models_dir}))")
    r = _run(code, {}, tmp_path)
    assert Path(r["dir"]) == models and Path(r["env"]) == models and r["auto"] == "1"
    assert Path(r["hy"]) == models / "tencent" / "Hunyuan3D-2.1"
    assert Path(r["esr"]) == models / "upscale" / "RealESRGAN_x4plus.pth"
    assert r["in"] is False


def test_move_tree_merges(tmp_path):
    from app import relocate

    src, dest = tmp_path / "a", tmp_path / "b"
    (src / "hf" / "hub").mkdir(parents=True)
    (src / "hf" / "hub" / "w.bin").write_bytes(b"x" * 100)
    (src / "rembg").mkdir()
    (src / "rembg" / "u2net.onnx").write_bytes(b"y" * 10)
    (dest / "rembg").mkdir(parents=True)
    (dest / "rembg" / "u2net.onnx").write_bytes(b"ya estaba")
    seen = []
    res = relocate.move_tree(src, dest, lambda d, t, n: seen.append((d, t)))
    assert res["moved"] == 1 and res["skipped"] == 1 and not res["errors"]
    assert (dest / "hf" / "hub" / "w.bin").stat().st_size == 100
    assert (dest / "rembg" / "u2net.onnx").read_bytes() == b"ya estaba"
    assert not (src / "hf").exists() and src.exists()  # la raíz se queda (puede ser un enlace)
    assert seen[-1][0] == seen[-1][1]


def test_keep_models_cache(monkeypatch):
    from server import profiles
    from server.pipelines import gpu_models as gm

    gm._CACHE.clear()
    monkeypatch.setattr(profiles, "active", lambda: dict(profiles.PROFILES["24"], id="24"))
    monkeypatch.setattr(gm, "_free_gb", lambda: 14.0)
    gm._get("hy21_shape", lambda: "forma")
    gm._get("hy2_paint", lambda: "textura")  # caben los dos con 24 GB
    assert set(gm._CACHE) == {"hy21_shape", "hy2_paint"}
    gm.unload_all()
    assert len(gm._CACHE) == 2
    gm.unload_all(force=True)
    assert not gm._CACHE
    monkeypatch.setattr(profiles, "active", lambda: dict(profiles.PROFILES["12"], id="12"))
    gm._get("hy21_shape", lambda: "forma")
    gm._get("hy2_paint", lambda: "textura")
    assert set(gm._CACHE) == {"hy2_paint"}  # con 12 GB, uno a la vez
    gm._CACHE.clear()
