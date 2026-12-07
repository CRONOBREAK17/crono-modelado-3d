"""«Conectar con Claude»: registra el servidor MCP de la app en Claude Desktop y Claude Code."""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout,
)

from app.paths import FROZEN, ROOT

NAME = "crono3d"


def mcp_command() -> tuple[str, list[str]]:
    """Comando que Claude ejecuta para hablar con la app."""
    if FROZEN:
        return str(Path(sys.executable).resolve()), ["--mcp"]
    return str(Path(sys.executable).resolve()), [str(ROOT / "run_app.py"), "--mcp"]


def server_entry() -> dict:
    cmd, args = mcp_command()
    return {"command": cmd, "args": args}


def config_snippet() -> str:
    return json.dumps({"mcpServers": {NAME: server_entry()}}, indent=2, ensure_ascii=False)


def claude_code_command() -> str:
    cmd, args = mcp_command()
    quoted = " ".join(f'"{a}"' if " " in a else a for a in [cmd, *args])
    return f"claude mcp add {NAME} --scope user -- {quoted}"


def desktop_config_paths() -> list[Path]:
    """Claude Desktop guarda la config en %APPDATA%\\Claude, o en la carpeta del paquete si se
    instaló desde la Microsoft Store / MSIX. Devuelve las que existen (o la normal si no hay ninguna)."""
    appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    found = [appdata / "Claude"]
    packages = local / "Packages"
    if packages.is_dir():
        found += [p / "LocalCache" / "Roaming" / "Claude" for p in packages.glob("Claude_*")]
    paths = [d / "claude_desktop_config.json" for d in found if d.is_dir()]
    return paths or [appdata / "Claude" / "claude_desktop_config.json"]


def desktop_status() -> str:
    """'ok' si todas las configs tienen la entrada actual, 'old' si apunta a otra ruta, 'none' si falta."""
    want = server_entry()
    states = []
    for p in desktop_config_paths():
        try:
            entry = json.loads(p.read_text(encoding="utf-8")).get("mcpServers", {}).get(NAME)
        except (OSError, ValueError):
            entry = None
        states.append("none" if not entry else "ok" if entry == want else "old")
    if all(s == "ok" for s in states):
        return "ok"
    return "old" if any(s != "none" for s in states) else "none"


def install_desktop() -> list[Path]:
    """Añade (o actualiza) la entrada en cada config de Claude Desktop. Hace copia antes de tocarla."""
    written = []
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    for p in desktop_config_paths():
        data: dict = {}
        if p.exists():
            text = p.read_text(encoding="utf-8").strip()
            if text:
                data = json.loads(text)  # si no es JSON válido, se avisa y no se toca
            shutil.copy2(p, p.with_name(f"{p.name}.bak_{stamp}"))
        p.parent.mkdir(parents=True, exist_ok=True)
        data.setdefault("mcpServers", {})[NAME] = server_entry()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
        written.append(p)
    return written


def install_claude_code() -> tuple[bool, str]:
    """Ejecuta `claude mcp add` si Claude Code está instalado."""
    exe = shutil.which("claude") or shutil.which("claude.cmd")
    if not exe:
        return False, "No encontré Claude Code (el comando «claude») en esta PC."
    cmd, args = mcp_command()
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    run = lambda *a: subprocess.run([exe, "mcp", *a], capture_output=True, text=True, timeout=60,  # noqa: E731
                                    creationflags=flags)
    run("remove", NAME, "--scope", "user")  # por si ya estaba con otra ruta
    r = run("add", NAME, "--scope", "user", "--", cmd, *args)
    out = (r.stdout + r.stderr).strip()
    return r.returncode == 0, out


class ConnectDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Conectar con Claude")
        self.setMinimumWidth(640)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 16)
        lay.setSpacing(10)
        k = QLabel("MCP")
        k.setObjectName("kicker")
        t = QLabel("Usa CRONO MODELADO 3D desde Claude")
        t.setObjectName("paneTitle")
        s = QLabel("Claude podrá generar modelos desde imagen o texto, optimizarlos, ponerles esqueleto y "
                   "animaciones y exportarlos a una carpeta, todo con esta app y en esta PC. Pídeselo en el chat, "
                   "por ejemplo: «Crea un cofre del tesoro low poly y expórtalo a FBX en Descargas».")
        s.setWordWrap(True)
        s.setObjectName("paneSub")
        for wdg in (k, t, s):
            lay.addWidget(wdg)

        lay.addWidget(self._section("Claude Desktop"))
        self.desk_state = QLabel()
        self.desk_state.setWordWrap(True)
        lay.addWidget(self.desk_state)
        row = QHBoxLayout()
        self.btn_desk = QPushButton("Añadir a Claude Desktop")
        self.btn_desk.setObjectName("primary")
        self.btn_desk.setMinimumHeight(36)
        self.btn_desk.clicked.connect(self._install_desktop)
        copy_json = QPushButton("Copiar configuración")
        copy_json.clicked.connect(lambda: self._copy(config_snippet(), copy_json))
        row.addWidget(self.btn_desk)
        row.addWidget(copy_json)
        row.addStretch(1)
        lay.addLayout(row)

        lay.addWidget(self._section("Claude Code"))
        code = QPlainTextEdit(claude_code_command())
        code.setReadOnly(True)
        code.setFixedHeight(66)
        lay.addWidget(code)
        row2 = QHBoxLayout()
        btn_code = QPushButton("Añadir a Claude Code")
        btn_code.setMinimumHeight(34)
        btn_code.clicked.connect(self._install_code)
        copy_cmd = QPushButton("Copiar comando")
        copy_cmd.clicked.connect(lambda: self._copy(claude_code_command(), copy_cmd))
        row2.addWidget(btn_code)
        row2.addWidget(copy_cmd)
        row2.addStretch(1)
        close = QPushButton("Cerrar")
        close.clicked.connect(self.accept)
        row2.addWidget(close)
        lay.addLayout(row2)

        note = QLabel("La app no tiene que estar abierta: Claude arranca el servidor local cuando lo necesita. "
                      "Si mueves la carpeta de la app, vuelve a pulsar «Añadir».")
        note.setWordWrap(True)
        note.setObjectName("paneSub")
        lay.addWidget(note)
        self._refresh()

    @staticmethod
    def _section(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("font-weight:700; margin-top:8px;")
        return lbl

    @staticmethod
    def _copy(text: str, btn: QPushButton):
        QGuiApplication.clipboard().setText(text)
        btn.setText("Copiado ✓")

    def _refresh(self):
        st = desktop_status()
        paths = "<br>".join(str(p) for p in desktop_config_paths())
        msg = {
            "ok": "✓ Ya está conectado. Reinicia Claude Desktop si no ves las herramientas «crono3d».",
            "old": "Conectado, pero con otra ruta de la app. Pulsa «Añadir» para actualizarla.",
            "none": "Todavía no está conectado.",
        }[st]
        self.desk_state.setTextFormat(Qt.RichText)
        self.desk_state.setText(f"{msg}<br><span style='font-size:8pt'>Configuración: {paths}</span>")
        self.btn_desk.setText("Actualizar en Claude Desktop" if st != "none" else "Añadir a Claude Desktop")

    def _install_desktop(self):
        try:
            written = install_desktop()
        except ValueError as exc:
            QMessageBox.warning(self, "Conectar con Claude",
                                f"La configuración de Claude Desktop no es JSON válido, no la toqué:\n{exc}")
            return
        except OSError as exc:
            QMessageBox.warning(self, "Conectar con Claude", f"No pude escribir la configuración:\n{exc}")
            return
        self._refresh()
        QMessageBox.information(
            self, "Conectar con Claude",
            "Listo. Guardé una copia de seguridad (.bak) y añadí «crono3d» en:\n"
            + "\n".join(str(p) for p in written)
            + "\n\nCierra Claude Desktop por completo (también desde la bandeja) y ábrelo otra vez.")

    def _install_code(self):
        ok, out = install_claude_code()
        if ok:
            QMessageBox.information(self, "Conectar con Claude",
                                    "Listo: «crono3d» quedó añadido a Claude Code para tu usuario.\n\n" + out)
        else:
            QMessageBox.warning(self, "Conectar con Claude",
                                f"No se pudo añadir automáticamente.\n{out}\n\n"
                                "Copia el comando y pégalo en una terminal.")
