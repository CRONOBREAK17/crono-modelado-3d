@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Falta el entorno. Ejecuta primero instalar.ps1 o setup_gpu.ps1
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m app.main
