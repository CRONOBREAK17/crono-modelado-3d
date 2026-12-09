"""«Instalar lo básico»: qué detecta y en qué orden lo pone a instalar."""
from app import base_setup as B
from app import components as comps


class _Mgr:
    def __init__(self):
        self.tasks, self.order = {}, []

    def enqueue(self, comp):
        self.order.append(comp)
        return comp


def _fake(monkeypatch, gpu: bool, ok: set[str]):
    checks = [comps.Check(n, "ok" if n in ok else "fail", n)
              for n in ("GPU NVIDIA", "CUDA Toolkit", "Visual Studio C++", "Git", "Blender")]
    monkeypatch.setattr(comps, "system_checks", lambda: checks)
    monkeypatch.setattr(B, "has_nvidia", lambda: gpu)
    monkeypatch.setattr(B, "refresh_path", lambda: None)
    for cid in ("blender", "env", "cpu"):
        monkeypatch.setattr(comps.by_id(cid), "installed", lambda cid=cid: cid + "_ok" in ok)
        monkeypatch.setattr(comps.by_id(cid), "wait_for", [])


def test_gpu_pc_installs_programs_then_engine(monkeypatch):
    _fake(monkeypatch, True, {"GPU NVIDIA", "Git"})
    pieces = B.survey()
    st = {p.id: p.state for p in pieces}
    assert st == {"gpu": "ok", "git": "ok", "vs": "missing", "cuda": "missing", "blender": "missing",
                  "engine": "missing"}
    mgr = _Mgr()
    B.enqueue_missing(mgr, pieces)
    ids = [c.id for c in mgr.order]
    assert ids == [B.PREREQ_TASK, "blender", "env"]
    assert mgr.order[0].script_args == ["-Items", "vs,cuda"]
    assert mgr.order[2].wait_for == [B.PREREQ_TASK]


def test_cpu_pc_skips_gpu_programs(monkeypatch):
    _fake(monkeypatch, False, {"blender_ok"})
    pieces = B.survey()
    assert {p.id for p in pieces if p.state == "na"} == {"gpu", "git", "vs", "cuda"}
    mgr = _Mgr()
    B.enqueue_missing(mgr, pieces)
    assert [c.id for c in mgr.order] == ["cpu"]


def test_nothing_missing_enqueues_nothing(monkeypatch):
    _fake(monkeypatch, True, {"GPU NVIDIA", "Git", "Visual Studio C++", "CUDA Toolkit", "blender_ok", "env_ok"})
    mgr = _Mgr()
    B.enqueue_missing(mgr, B.survey())
    assert mgr.order == []
