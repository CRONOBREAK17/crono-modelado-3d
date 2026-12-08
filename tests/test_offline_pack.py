"""Paquete sin internet: espera a las descargas elegidas antes de armarse."""
import pytest

pytest.importorskip("PySide6")
from app import components as comps  # noqa: E402
from app.downloads import DownloadManager, Task  # noqa: E402


def _pack(wait):
    return comps.Component(id="offline_pack", name="Paquete", description="", kind="env",
                           estimate_bytes=1, needed_for="", script="make_offline_pack.ps1", wait_for=wait)


def test_pack_waits_for_selected_downloads():
    mgr = DownloadManager()
    dl = Task(comp=comps.by_id("rembg"), total=1)
    dl.status = "descargando"
    mgr.tasks["rembg"] = dl
    pack = Task(comp=_pack(["rembg"]), total=1)
    assert mgr._waiting(pack) and "Quitar fondo" in pack.message
    dl.status = "completado"
    assert not mgr._waiting(pack)


def test_pack_fails_if_a_download_failed(monkeypatch):
    mgr = DownloadManager()
    dl = Task(comp=comps.by_id("rembg"), total=1)
    dl.status = "error"
    mgr.tasks["rembg"] = dl
    monkeypatch.setattr(comps.Component, "installed", lambda self: False)
    with pytest.raises(RuntimeError, match="No se completó"):
        mgr._run_env(Task(comp=_pack(["rembg"]), total=1))
