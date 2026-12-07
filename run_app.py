"""Punto de entrada del exe (PyInstaller).

  (sin argumentos)  la app de escritorio
  --mcp             servidor MCP por stdio para Claude Desktop / Claude Code
  --server          sólo el servidor local (modo simulado si no hay motor de IA instalado)
"""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--mcp" in sys.argv:
        from app.mcp_server import main
    elif "--server" in sys.argv:
        import app.paths  # noqa: F401  (fija CRONO3D_ROOT antes de cargar el servidor)
        from server.main import main
    else:
        from app.main import main

    main()
