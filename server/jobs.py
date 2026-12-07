"""Cola de trabajos con un solo worker.

Un solo worker garantiza que sólo un modelo pesado esté en VRAM a la vez,
que es lo que permite trabajar con 12 GB.
"""
from __future__ import annotations

import json
import queue
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import config


@dataclass
class Job:
    id: str
    kind: str
    params: dict[str, Any]
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0
    message: str = ""
    created: float = field(default_factory=time.time)
    finished: float | None = None
    outputs: dict[str, str] = field(default_factory=dict)  # nombre -> ruta relativa a JOBS_DIR
    error: str | None = None

    @property
    def dir(self) -> Path:
        return config.JOBS_DIR / self.id

    def to_dict(self) -> dict:
        return asdict(self)


class JobContext:
    """Lo que recibe cada pipeline: carpeta de trabajo y reporte de progreso."""

    def __init__(self, job: Job, manager: "JobManager"):
        self.job = job
        self._manager = manager

    @property
    def dir(self) -> Path:
        return self.job.dir

    def progress(self, value: float, message: str = "") -> None:
        self.job.progress = max(0.0, min(1.0, value))
        if message:
            self.job.message = message
        self._manager.save(self.job)

    def add_output(self, name: str, path: Path) -> None:
        self.job.outputs[name] = path.relative_to(config.JOBS_DIR).as_posix()
        self._manager.save(self.job)


Runner = Callable[[JobContext, dict], None]


class JobManager:
    def __init__(self, runners: dict[str, Runner]):
        self.runners = runners
        self.jobs: dict[str, Job] = {}
        self._q: "queue.Queue[str]" = queue.Queue()
        self._lock = threading.Lock()
        self._load_existing()
        self._thread = threading.Thread(target=self._worker, daemon=True, name="crono3d-worker")
        self._thread.start()

    def _load_existing(self) -> None:
        for meta in config.JOBS_DIR.glob("*/job.json"):
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                job = Job(**data)
                if job.status in ("queued", "running"):
                    job.status = "error"
                    job.error = "El servidor se reinició antes de terminar."
                self.jobs[job.id] = job
            except Exception:
                continue

    def save(self, job: Job) -> None:
        job.dir.mkdir(parents=True, exist_ok=True)
        tmp = job.dir / "job.json.tmp"
        tmp.write_text(json.dumps(job.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(job.dir / "job.json")

    def submit(self, kind: str, params: dict, job_id: str | None = None) -> Job:
        if kind not in self.runners:
            raise KeyError(f"Tipo de trabajo desconocido: {kind}")
        job = Job(id=job_id or uuid.uuid4().hex[:12], kind=kind, params=params)
        with self._lock:
            self.jobs[job.id] = job
        self.save(job)
        self._q.put(job.id)
        return job

    def new_id(self) -> str:
        return uuid.uuid4().hex[:12]

    def list(self) -> list[Job]:
        return sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def _worker(self) -> None:
        while True:
            job_id = self._q.get()
            job = self.jobs.get(job_id)
            if job is None:
                continue
            job.status = "running"
            job.message = "Iniciando…"
            self.save(job)
            ctx = JobContext(job, self)
            try:
                self.runners[job.kind](ctx, job.params)
                job.status = "done"
                job.progress = 1.0
                job.message = job.message or "Listo"
            except Exception as exc:  # noqa: BLE001
                job.status = "error"
                job.error = f"{exc}\n\n{traceback.format_exc()}"
                job.message = str(exc)
            finally:
                job.finished = time.time()
                self.save(job)
                from .gpu import free_vram

                free_vram()
