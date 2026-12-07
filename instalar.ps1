# Instalación base (sin GPU): UI + servidor + modo simulado.
# En la PC con la RTX 3060 usa setup_gpu.ps1, que llama a este script primero.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Instalando uv (gestor de Python)..." -ForegroundColor Cyan
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

# Un .venv copiado de otra PC apunta a rutas de esa PC: se recrea.
$ok = $false
if (Test-Path .venv\Scripts\python.exe) {
    & .venv\Scripts\python.exe -c "import sys" 2>$null
    $ok = ($LASTEXITCODE -eq 0)
}
if (-not $ok) {
    Write-Host "Creando entorno Python 3.11..." -ForegroundColor Cyan
    uv venv .venv --python 3.11 --clear
}
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
Write-Host "Base instalada. Abre 'Iniciar CRONO 3D.bat'." -ForegroundColor Green
