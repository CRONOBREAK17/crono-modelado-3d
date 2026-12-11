"""Gestor de descargas en segundo plano y su panel.

Las descargas corren en hilos de Python; la UI lee su estado con un
QTimer, así se puede seguir usando la app mientras bajan.
Soporta pausar y reanudar (continúa el archivo .part con HTTP Range).
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea,
    QVBoxLayout, QWidget,
)

from . import components as comps
from .paths import ROOT, TOOLS_DIR

MAX_PARALLEL = 2
CHUNK = 1024 * 1024


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} TB"


@dataclass
class Task:
    comp: comps.Component
    status: str = "en cola"  # en cola | descargando | instalando | pausado | completado | error | cancelado
    done: int = 0
    total: int = 0
    speed: float = 0.0
    message: str = ""
    log: list[str] = field(default_factory=list)
    started: float = 0.0
    _pause: threading.Event = field(default_factory=threading.Event)
    _cancel: threading.Event = field(default_factory=threading.Event)

    @property
    def progress(self) -> float:
        return self.done / self.total if self.total else 0.0

    @property
    def active(self) -> bool:
        return self.status in ("en cola", "descargando", "instalando")

    @property
    def eta(self) -> str:
        if self.speed <= 0 or not self.total:
            return ""
        s = int((self.total - self.done) / self.speed)
        return f"{s // 3600}h {s % 3600 // 60}m" if s >= 3600 else f"{s // 60}m {s % 60}s"


class _Stopped(Exception):
    pass


class DownloadManager:
    def __init__(self, token_getter=lambda: ""):
        self.tasks: dict[str, Task] = {}
        self._lock = threading.Lock()
        self._token = token_getter
        self.on_finished = None  # callback(task) llamado desde un hilo de trabajo

    # ------------------------------------------------------------- API
    def enqueue(self, comp: comps.Component) -> Task:
        with self._lock:
            t = self.tasks.get(comp.id)
            if t and t.active:
                return t
            t = Task(comp=comp, total=comp.size)
            self.tasks[comp.id] = t
        self._schedule()
        return t

    def pause(self, cid: str) -> None:
        t = self.tasks.get(cid)
        if t and t.status in ("descargando", "en cola") and t.comp.kind != "env":
            t._pause.set()
            if t.status == "en cola":
                t.status = "pausado"

    def resume(self, cid: str) -> None:
        t = self.tasks.get(cid)
        if t and t.status in ("pausado", "error", "cancelado"):
            t._pause.clear()
            t._cancel.clear()
            t.status = "en cola"
            t.message = ""
            self._schedule()

    def cancel(self, cid: str) -> None:
        t = self.tasks.get(cid)
        if t and t.status not in ("completado",):
            t._cancel.set()
            if t.status in ("en cola", "pausado"):
                t.status = "cancelado"

    def summary(self) -> tuple[int, float]:
        """(descargas activas, progreso global 0..1)."""
        act = [t for t in self.tasks.values() if t.active]
        total = sum(t.total for t in act)
        done = sum(t.done for t in act)
        return len(act), (done / total if total else 0.0)

    # ------------------------------------------------------ planificador
    def _schedule(self) -> None:
        with self._lock:
            running = sum(1 for t in self.tasks.values() if t.status in ("descargando", "instalando"))
            for t in self.tasks.values():
                if running >= MAX_PARALLEL:
                    break
                if t.status == "en cola" and not t._pause.is_set() and not self._waiting(t):
                    t.status = "descargando" if t.comp.kind != "env" else "instalando"
                    t.started = time.time()
                    threading.Thread(target=self._run, args=(t,), daemon=True,
                                     name=f"dl-{t.comp.id}").start()
                    running += 1

    def _waiting(self, t: Task) -> bool:
        """¿Hay descargas previas (wait_for) todavía en curso? Mientras, la tarea sigue en cola."""
        pend = [d.comp.name for i in t.comp.wait_for if (d := self.tasks.get(i)) and d.active]
        if pend:
            t.message = "Esperando a que terminen: " + ", ".join(pend)
        return bool(pend)

    def _run(self, t: Task) -> None:
        try:
            if t.comp.kind == "env":
                self._run_env(t)
            else:
                self._run_files(t)
            t.status = "completado"
            t.done = t.total
            t.speed = 0
            t.message = "Instalado"
        except _Stopped:
            if t._cancel.is_set():
                t.status, t.message = "cancelado", "Cancelado"
            else:
                t.status, t.message = "pausado", "En pausa"
            t.speed = 0
        except Exception as exc:  # noqa: BLE001
            t.status = "error"
            t.message = str(exc)[:300]
            t.speed = 0
        finally:
            if self.on_finished:
                try:
                    self.on_finished(t)
                except Exception:
                    pass
            self._schedule()
            if t.status in ("completado", "error", "cancelado"):
                # Una tarea en espera (p. ej. el motor de IA) puede depender de ésta: volver a mirar.
                threading.Timer(0.5, self._schedule).start()

    # ------------------------------------------------------- descargas
    def _run_files(self, t: Task) -> None:
        comp = t.comp
        token = self._token() if comp.gated or comp.kind == "hf" else ""
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30, read=120),
                          headers={"User-Agent": "crono3d-downloader"}) as client:
            if not comp.files:
                t.message = "Consultando archivos…"
                comps.resolve(comp, client, token)
                if not comp.files:
                    raise RuntimeError(comp.size_error or "No se encontraron archivos para descargar")
            t.total = sum(f["size"] for f in comp.files) or comp.size
            t.done = sum(self._existing(f) for f in comp.files)
            for f in comp.files:
                self._download(t, client, f, headers)
        # Nunca marcar como instalado algo a medias (un .part que no llegó a su tamaño).
        short = [f["path"] for f in comp.files
                 if not Path(f["dest"]).exists() or (f["size"] and Path(f["dest"]).stat().st_size != f["size"])]
        if short:
            raise RuntimeError("Descarga incompleta: " + ", ".join(short) + ". Pulsa «Reintentar»: sigue donde quedó.")
        if comp.kind == "hf":
            comps.write_hf_marker(comp)
        elif comp.kind == "blender":
            t.status = "instalando"
            t.message = "Descomprimiendo Blender…"
            zpath = Path(comp.files[0]["dest"])
            with zipfile.ZipFile(zpath) as z:
                z.extractall(TOOLS_DIR)
            zpath.unlink(missing_ok=True)

    @staticmethod
    def _existing(f: dict) -> int:
        dest = Path(f["dest"])
        if dest.exists() and (not f["size"] or dest.stat().st_size == f["size"]):
            return f["size"] or dest.stat().st_size
        part = dest.with_name(dest.name + ".part")
        return part.stat().st_size if part.exists() else 0

    def _download(self, t: Task, client: httpx.Client, f: dict, headers: dict) -> None:
        dest = Path(f["dest"])
        if dest.exists() and (not f["size"] or dest.stat().st_size == f["size"]):
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        for attempt in range(4):
            have = part.stat().st_size if part.exists() else 0
            h = dict(headers)
            if have:
                h["Range"] = f"bytes={have}-"
            t.message = f"{f['path']}"
            try:
                with client.stream("GET", f["url"], headers=h) as r:
                    if r.status_code in (401, 403):
                        raise RuntimeError(
                            "Acceso denegado. Acepta la licencia del modelo en Hugging Face y pon tu token "
                            "en Requisitos.")
                    if r.status_code == 416:  # ya completo
                        break
                    r.raise_for_status()
                    if have and r.status_code == 200:  # el servidor ignoró Range
                        t.done -= have
                        have = 0
                    mode = "ab" if have else "wb"
                    last_t, last_b = time.time(), t.done
                    with part.open(mode) as fh:
                        for chunk in r.iter_bytes(CHUNK):
                            if t._cancel.is_set() or t._pause.is_set():
                                raise _Stopped()
                            fh.write(chunk)
                            t.done += len(chunk)
                            now = time.time()
                            if now - last_t >= 0.5:
                                inst = (t.done - last_b) / (now - last_t)
                                t.speed = inst if t.speed == 0 else t.speed * 0.7 + inst * 0.3
                                last_t, last_b = now, t.done
                break
            except (_Stopped, RuntimeError):
                raise
            except Exception as exc:  # noqa: BLE001
                if attempt == 3:
                    raise RuntimeError(f"Falló {f['path']}: {exc}") from exc
                t.message = f"Reintentando {f['path']} ({attempt + 1}/3)…"
                time.sleep(2 * (attempt + 1))
        if part.exists():
            got = part.stat().st_size
            if f["size"] and got != f["size"]:
                raise RuntimeError(f"Descarga incompleta de {f['path']} ({got} de {f['size']} bytes). "
                                   "Pulsa «Reintentar»: sigue donde quedó.")
            part.replace(dest)

    # ------------------------------------------------- entorno de IA
    def _run_env(self, t: Task) -> None:
        failed = [d.comp.name for i in t.comp.wait_for
                  if (d := self.tasks.get(i)) and d.status != "completado" and not d.comp.installed()]
        if failed:
            raise RuntimeError("Antes falló: " + ", ".join(failed) + ". Reintenta ese paso y luego éste.")
        script = ROOT / (t.comp.script or "setup_gpu.ps1")
        if not script.exists():
            raise RuntimeError(f"No encuentro {script}")
        steps_total = len(re.findall(r'^\s*Step "', script.read_text(encoding="utf-8-sig"), re.M)) or 8
        t.total = t.comp.size
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), *t.comp.script_args],
            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", creationflags=flags,
        )
        steps = 0
        assert proc.stdout
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            t.log.append(line)
            del t.log[:-400]
            m = re.match(r"=== (.+) ===", line)
            if m:
                steps += 1
                t.message = m.group(1)
                t.done = int(t.total * min(steps / steps_total, 0.98))
            elif line.startswith("ERROR"):
                t.message = line
            if t._cancel.is_set():
                _kill_tree(proc)
                raise _Stopped()
        if proc.wait() != 0:
            err = next((l for l in reversed(t.log) if l.startswith("ERROR")), t.log[-1] if t.log else "")
            raise RuntimeError(err or f"{script.name} terminó con código {proc.returncode}")


def _kill_tree(proc: subprocess.Popen) -> None:
    """Corta el script y lo que haya lanzado (pip, curl, robocopy…)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        proc.kill()


# ======================================================================= UI
STATUS_ICON = {
    "en cola": "⏳︎", "descargando": "⬇︎", "instalando": "⚙", "pausado": "⏸",
    "completado": "✔", "error": "✖", "cancelado": "■",
}


class TaskRow(QFrame):
    def __init__(self, mgr: DownloadManager, cid: str):
        super().__init__()
        self.setObjectName("card")
        self.mgr, self.cid = mgr, cid
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        top = QHBoxLayout()
        self.title = QLabel()
        self.title.setStyleSheet("font-weight:600;")
        top.addWidget(self.title, 1)
        self.btn_pause = QPushButton("Pausar")
        self.btn_pause.clicked.connect(self._toggle)
        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.clicked.connect(lambda: self.mgr.cancel(self.cid))
        top.addWidget(self.btn_pause)
        top.addWidget(self.btn_cancel)
        lay.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        lay.addWidget(self.bar)
        self.info = QLabel()
        self.info.setObjectName("muted")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

    def _toggle(self):
        t = self.mgr.tasks[self.cid]
        if t.status in ("pausado", "error", "cancelado"):
            self.mgr.resume(self.cid)
        else:
            self.mgr.pause(self.cid)

    def refresh(self):
        t = self.mgr.tasks[self.cid]
        self.title.setText(f"{STATUS_ICON.get(t.status, '')}  {t.comp.name}")
        self.bar.setValue(int(t.progress * 1000))
        self.bar.setFormat(f"{t.progress * 100:.1f}%")
        parts = [t.status.capitalize()]
        if t.comp.kind == "env":
            parts.append(f"paso: {t.message}" if t.message else "")
        else:
            parts.append(f"{human(t.done)} de {human(t.total)}")
            if t.status == "descargando" and t.speed:
                parts.append(f"{human(t.speed)}/s · faltan {t.eta}")
            if t.message and t.status in ("error", "descargando", "instalando"):
                parts.append(t.message)
        self.info.setText(" · ".join(p for p in parts if p))
        is_env = t.comp.kind == "env"
        if t.status in ("pausado", "error", "cancelado"):
            self.btn_pause.setText("Reintentar" if t.status != "pausado" else "Reanudar")
            self.btn_pause.setEnabled(True)
        else:
            self.btn_pause.setText("Pausar")
            self.btn_pause.setEnabled(t.active and not is_env)
        self.btn_cancel.setEnabled(t.status not in ("completado", "cancelado"))
        self.btn_pause.setVisible(t.status != "completado")
        self.btn_cancel.setVisible(t.status != "completado")


class DownloadsPanel(QDialog):
    """Ventana flotante con el progreso de todas las descargas."""

    changed = Signal()

    def __init__(self, mgr: DownloadManager, parent=None):
        super().__init__(parent)
        self.mgr = mgr
        self.setWindowTitle("Descargas")
        self.setWindowFlag(Qt.Tool, True)
        self.resize(560, 520)
        lay = QVBoxLayout(self)
        head = QLabel("Descargas")
        head.setObjectName("title")
        lay.addWidget(head)
        self.summary = QLabel()
        self.summary.setObjectName("subtitle")
        lay.addWidget(self.summary)
        self.total_bar = QProgressBar()
        self.total_bar.setRange(0, 1000)
        lay.addWidget(self.total_bar)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self.inner = QWidget()
        self.rows_lay = QVBoxLayout(self.inner)
        self.rows_lay.addStretch(1)
        scroll.setWidget(self.inner)
        lay.addWidget(scroll, 1)
        self.empty = QLabel("No hay descargas. Elige componentes en la pantalla de Requisitos.")
        self.empty.setObjectName("muted")
        self.rows_lay.insertWidget(0, self.empty)
        self.rows: dict[str, TaskRow] = {}
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(400)

    def refresh(self):
        for cid in self.mgr.tasks:
            if cid not in self.rows:
                row = TaskRow(self.mgr, cid)
                self.rows[cid] = row
                self.rows_lay.insertWidget(self.rows_lay.count() - 1, row)
        self.empty.setVisible(not self.rows)
        if not self.isVisible():
            return
        for row in self.rows.values():
            row.refresh()
        n, prog = self.mgr.summary()
        speed = sum(t.speed for t in self.mgr.tasks.values() if t.status == "descargando")
        self.total_bar.setValue(int(prog * 1000))
        self.total_bar.setFormat(f"{prog * 100:.1f}%")
        self.summary.setText(f"{n} en curso · {human(speed)}/s" if n else "Sin descargas activas")
