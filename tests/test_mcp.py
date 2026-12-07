"""Servidor MCP y botón «Conectar con Claude»."""
import asyncio
import json

from app import claude_connect as cc


def test_mcp_tools_registered():
    from app import mcp_server

    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {t.name for t in tools}
    assert {"crono3d_status", "generate_from_image", "generate_from_text", "rig_model", "export_model",
            "wait_job", "list_jobs", "remesh_model", "texture_model"} <= names
    gen = next(t for t in tools if t.name == "generate_from_image")
    assert "wait_seconds" in gen.description  # nota añadida por el decorador
    assert "ctx" not in json.dumps(gen.input_schema)


def test_model_source(tmp_path):
    from app.mcp_server import _model_source

    assert _model_source("abc123") == ({"source": "abc123"}, [])
    f = tmp_path / "a.glb"
    f.write_bytes(b"x")
    assert _model_source(str(f)) == ({}, [f])


def test_install_desktop_keeps_other_servers(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    cfg = tmp_path / "roaming" / "Claude" / "claude_desktop_config.json"
    pkg = tmp_path / "local" / "Packages" / "Claude_abc" / "LocalCache" / "Roaming" / "Claude"
    cfg.parent.mkdir(parents=True)
    pkg.mkdir(parents=True)
    cfg.write_text(json.dumps({"mcpServers": {"otro": {"command": "x"}}, "theme": "dark"}), encoding="utf-8")
    assert cc.desktop_status() == "none"
    written = cc.install_desktop()
    assert len(written) == 2
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["theme"] == "dark" and "otro" in data["mcpServers"]
    assert data["mcpServers"]["crono3d"]["args"][-1] == "--mcp"
    assert list(cfg.parent.glob("*.bak_*"))
    assert cc.desktop_status() == "ok"
    assert "claude mcp add crono3d --scope user --" in cc.claude_code_command()
