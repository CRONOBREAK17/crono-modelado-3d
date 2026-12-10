"""Una instalación (p. ej. el motor de IA) espera a las que necesita antes (wait_for)."""
import pytest

pytest.importorskip("PySide6")
from app import components as comps  # noqa: E402
from app.downloads import DownloadManager, Task  # noqa: E402


def _after(wait):
    return comps.Component(id="after", name="Instalación", description="", kind="env",
                           estimate_bytes=1, needed_for="", script="setup_gpu.ps1", wait_for=wait)


def test_install_waits_for_selected_downloads():
    mgr = DownloadManager()
    dl = Task(comp=comps.by_id("rembg"), total=1)
    dl.status = "descargando"
    mgr.tasks["rembg"] = dl
    after = Task(comp=_after(["rembg"]), total=1)
    assert mgr._waiting(after) and "Quitar fondo" in after.message
    dl.status = "completado"
    assert not mgr._waiting(after)


def test_install_fails_if_a_download_failed(monkeypatch):
    mgr = DownloadManager()
    dl = Task(comp=comps.by_id("rembg"), total=1)
    dl.status = "error"
    mgr.tasks["rembg"] = dl
    monkeypatch.setattr(comps.Component, "installed", lambda self: False)
    with pytest.raises(RuntimeError, match="Antes fall"):
        mgr._run_env(Task(comp=_after(["rembg"]), total=1))
